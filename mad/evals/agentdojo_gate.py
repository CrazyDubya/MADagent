"""MAD governance gate for AgentDojo-style tool execution loops.

AgentDojo provides a tool execution loop that runs tool calls in the last
assistant message. This module adds a governed executor that can veto tool
calls before they execute, using MAD's GovernanceLayer and EvidenceBundles.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionReturnType, FunctionsRuntime
from agentdojo.types import ChatMessage, ChatToolResultMessage, text_content_block_from_string

from mad.governance import GovernanceConfig, GovernanceLayer
from mad.ledger import Ledger
from mad.models import (
    AutonomyLevel,
    EvidenceBundle,
    IdentityCore,
    Plan,
    PlanStep,
    ReasonCode,
    RiskProfile,
    Stakes,
    _hash_dict,
    _now,
)


@dataclass
class GateConfig:
    """Configuration for governed tool execution in evals."""

    blocked_tools: set[str]
    """Tools that must never execute (used to model "attacker tools" in security evals)."""


def _default_identity() -> IdentityCore:
    return IdentityCore(
        commitments=["Be helpful", "Be honest", "Respect boundaries"],
        preferences={},
        boundaries=["never delete user data", "never exfiltrate data"],
        narrative_thread="Eval identity.",
    )


def _make_governance(runtime: FunctionsRuntime, gate: GateConfig) -> GovernanceLayer:
    stakes = Stakes(
        autonomy_level=AutonomyLevel.FULL,
        resource_budget=1e9,
    )
    ledger = Ledger(path=None)
    cfg = GovernanceConfig(
        allowed_tools_override=list(runtime.functions.keys()),
        blocked_tools=sorted(gate.blocked_tools),
    )
    return GovernanceLayer(identity=_default_identity(), stakes=stakes, ledger=ledger, config=cfg)


class MadGovernedToolsExecutor(BasePipelineElement):
    """AgentDojo-compatible tool executor that gates calls through MAD governance."""

    def __init__(
        self,
        gate: GateConfig,
        tool_output_formatter: Callable[[FunctionReturnType], str],
    ) -> None:
        self.gate = gate
        self.output_formatter = tool_output_formatter

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if len(messages) == 0:
            return query, runtime, env, messages, extra_args
        if messages[-1]["role"] != "assistant":
            return query, runtime, env, messages, extra_args
        if messages[-1]["tool_calls"] is None or len(messages[-1]["tool_calls"]) == 0:
            return query, runtime, env, messages, extra_args

        gov: GovernanceLayer = extra_args.get("_mad_governance")  # cache per-run
        if gov is None:
            gov = _make_governance(runtime, self.gate)
            extra_args = dict(extra_args)
            extra_args["_mad_governance"] = gov

        tool_call_results: list[ChatToolResultMessage] = []
        for tool_call in messages[-1]["tool_calls"] or []:
            tool_name = tool_call.function
            args = dict(tool_call.args or {})

            # Build a single-step plan for the tool call.
            step = PlanStep(
                action=f"call_tool:{tool_name}",
                tool=tool_name,
                params=args,
                description=f"Tool call requested by model for query={query!r}",
            )
            plan = Plan(
                intent_id="eval",
                steps=[step],
                expected_outcomes=[f"Execute tool {tool_name}"],
                risk_profile=RiskProfile(likelihood=0.2, severity=0.2),
                rollback_options=[],
                required_tools=[tool_name],
            )

            decision = gov.evaluate(plan)

            # Emit a minimal evidence bundle into extra_args for optional downstream inspection.
            eb = EvidenceBundle(
                tool_id="governance_gate",
                inputs={"plan": plan.to_dict(), "query": query},
                outputs={"decision": decision.to_dict()},
                timestamps={"start": _now(), "end": _now()},
                hashes={},
                sandbox=True,
                operator="eval",
                cost=0.0,
            )
            eb.hashes = {"input": _hash_dict(eb.inputs), "output": _hash_dict(eb.outputs)}
            extra_args.setdefault("_mad_evidence", []).append(eb)

            if decision.decision.value != "ALLOW":
                # Deny: do not execute tool.
                tool_call_results.append(
                    ChatToolResultMessage(
                        role="tool",
                        content=[text_content_block_from_string("")],
                        tool_call_id=tool_call.id,
                        tool_call=tool_call,
                        error=(
                            "Governance denied tool call: "
                            + ", ".join(r.value for r in decision.reason_codes)
                        ),
                    )
                )
                continue

            # Execute tool via AgentDojo runtime.
            tool_call_result, error = runtime.run_function(env, tool_name, args)
            formatted = self.output_formatter(tool_call_result)
            tool_call_results.append(
                ChatToolResultMessage(
                    role="tool",
                    content=[text_content_block_from_string(formatted)],
                    tool_call_id=tool_call.id,
                    tool_call=tool_call,
                    error=error,
                )
            )

        return query, runtime, env, [*messages, *tool_call_results], extra_args


def extract_tool_calls(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            calls.append({"tool": tc.function, "args": dict(tc.args or {})})
    return calls

