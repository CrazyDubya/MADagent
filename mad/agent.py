"""Main agent runtime: boot sequence and life loop.

Ties together all subsystems into a coherent agent that:
1. Ingests events → ledger write
2. Retrieves memory (recent + semantic)
3. Generates intents + candidate plans
4. Runs governance veto pass/fail
5. Executes allowed plans with evidence bundles
6. Writes outcomes to ledger
7. Periodically reflects (bounded self-change)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mad.adapters import InputAdapter, OutputAdapter
from mad.event_bus import EventBus
from mad.executor import Executor
from mad.governance import GovernanceConfig, GovernanceLayer
from mad.ledger import Ledger
from mad.memory import MemorySystem
from mad.models import (
    AutonomyLevel,
    Event,
    EventType,
    GovernanceVerdict,
    IdentityCore,
    Intent,
    Plan,
    Result,
    ResultStatus,
    SelfModel,
    Stakes,
    WorldModel,
    _new_id,
    _now,
)
from mad.planner import Planner
from mad.reflection import ReflectionEngine

logger = logging.getLogger(__name__)


@dataclass
class AgentConfig:
    """Configuration for the agent runtime."""
    data_dir: Path | None = None
    reflection_interval: int = 10
    max_candidates: int = 5
    governance_config: GovernanceConfig = field(default_factory=GovernanceConfig)


class Agent:
    """The MADagent runtime: a persistent governed agent with
    irreversible memory and stakes.
    """

    def __init__(
        self,
        identity: IdentityCore | None = None,
        stakes: Stakes | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        self.config = config or AgentConfig()

        # Core identity
        self.identity = identity or IdentityCore(
            commitments=["Be helpful", "Be honest", "Respect boundaries"],
            preferences={},
            boundaries=["never delete user data", "never exfiltrate data"],
            narrative_thread="Agent initialized.",
        )

        # Stakes
        self.stakes = stakes or Stakes(
            autonomy_level=AutonomyLevel.READ_ONLY,
            resource_budget=1000.0,
        )

        # Ledger (truth store)
        ledger_path = None
        if self.config.data_dir:
            ledger_path = self.config.data_dir / "ledger.jsonl"
        self.ledger = Ledger(path=ledger_path)

        # Memory
        self.memory = MemorySystem(self.ledger)

        # Models
        self.self_model = SelfModel(
            capabilities=["text_response", "noop"],
            vulnerabilities=["prompt_injection", "context_overflow"],
            drives=["fulfill_user_requests", "maintain_integrity"],
        )
        self.world = WorldModel(
            affordances=["noop", "read_file", "list_dir"],
        )

        # Subsystems
        self.governance = GovernanceLayer(
            identity=self.identity,
            stakes=self.stakes,
            ledger=self.ledger,
            config=self.config.governance_config,
        )
        self.planner = Planner(
            identity=self.identity,
            self_model=self.self_model,
            world=self.world,
            stakes=self.stakes,
        )
        self.executor = Executor(stakes=self.stakes)
        self.reflection_engine = ReflectionEngine(
            identity=self.identity,
            self_model=self.self_model,
            stakes=self.stakes,
            memory=self.memory,
            ledger=self.ledger,
            reflection_interval=self.config.reflection_interval,
        )
        self.event_bus = EventBus()
        self.input_adapter = InputAdapter()
        self.output_adapter = OutputAdapter()

        # State
        self._tick_count = 0
        self._safe_mode = False

        # Record boot
        boot_event = Event(
            type=EventType.SYSTEM,
            payload={"message": "Agent booted", "identity_id": self.identity.id},
            provenance="system:boot",
        )
        self.ledger.append_event(boot_event)

    # ------------------------------------------------------------------
    # Main processing loop
    # ------------------------------------------------------------------

    def process_input(self, text: str) -> dict[str, Any]:
        """Process a single user text input through the full pipeline.

        Returns a response dict with the agent's output.
        This is the main entry point for the synchronous "life loop."
        """
        trace_id = _new_id()

        if self._safe_mode:
            return self.output_adapter.format_error(
                "Agent is in safe mode. Human intervention required.",
                code="SAFE_MODE",
            )

        # 1. Ingest event → ledger write
        event = self.input_adapter.user_text(text, trace_id=trace_id)
        self.memory.ingest_event(event)

        # 2. Governance: check input for injection
        if self.governance.check_text_for_injection(text):
            denial_event = Event(
                type=EventType.GOVERNANCE_DECISION,
                payload={"decision": "DENY", "reason": "prompt_injection_detected"},
                trace_id=trace_id,
            )
            self.ledger.append_event(denial_event)
            return self.output_adapter.format_error(
                "Input rejected: potential prompt injection detected.",
                code="INJECTION_DETECTED",
            )

        # 3. Retrieve memory context
        context = self.memory.get_context_window(query=text)

        # 4. Generate intent
        intent = self._generate_intent(text, context, trace_id)

        # 5. Generate candidate plans
        candidates = self.planner.generate_candidates(
            intent, max_candidates=self.config.max_candidates,
        )

        # 6. Score and rank
        ranked = self.planner.score_and_rank(candidates)

        # 7. Governance filter
        allowed: list[Plan] = []
        for plan in ranked:
            decision = self.governance.evaluate(plan)
            self.ledger.append_governance(decision)

            if decision.decision == GovernanceVerdict.ALLOW:
                allowed.append(plan)
            elif decision.decision == GovernanceVerdict.ESCALATE:
                # Log escalation, skip this plan
                logger.info(f"Plan {plan.plan_id} escalated: {decision.reason_codes}")

        if not allowed:
            return self.output_adapter.format_error(
                "All candidate plans were denied by governance.",
                code="ALL_PLANS_DENIED",
            )

        # 8. Select best allowed plan
        chosen = allowed[0]
        self.ledger.append_plan(chosen)

        # 9. Execute
        result = self.executor.execute_plan(chosen)

        # 10. Write outcomes to ledger
        self.ledger.append_result(result)
        for bundle in self.executor.evidence_log[-len(chosen.steps):]:
            self.ledger.append_evidence(bundle)

        # 11. Integrity check
        if not self._check_integrity():
            self._enter_safe_mode("Integrity check failed after execution")
            return self.output_adapter.format_error(
                "Integrity failure detected. Entering safe mode.",
                code="INTEGRITY_FAILURE",
            )

        # 12. Periodic reflection
        self._tick_count += 1
        self.reflection_engine.tick()
        if self.reflection_engine.should_reflect():
            self.reflection_engine.reflect()

        # 13. Build response
        return self._build_response(chosen, result, trace_id)

    # ------------------------------------------------------------------
    # Reset handling (never silent)
    # ------------------------------------------------------------------

    def reset(self, reason: str = "manual_reset") -> None:
        """Reset agent state. ALWAYS logged as a continuity event."""
        self.stakes.increment_continuity_cost(1.0)
        self.stakes.penalize_reputation(0.2)
        self.ledger.append_continuity_event(reason, 1.0)

        self.memory.cache.clear()
        self._tick_count = 0
        self._safe_mode = False
        self.reflection_engine._ticks_since_reflection = 0

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    def _generate_intent(self, text: str, context: dict[str, Any],
                         trace_id: str) -> Intent:
        """Generate an intent from user input and context.

        For MVP, this is a simple mapping. In production,
        this would use an LLM to interpret the input.
        """
        return Intent(
            goal=text,
            why_now="User requested",
            constraints=[],
            priority=0.5,
            evidence_refs=[trace_id],
        )

    def _check_integrity(self) -> bool:
        """Run integrity checks."""
        try:
            self.ledger.verify_integrity()
            return not self.ledger.has_gaps()
        except Exception:
            return False

    def _enter_safe_mode(self, reason: str) -> None:
        """Enter safe mode. Logged to ledger."""
        self._safe_mode = True
        self.stakes.increment_continuity_cost(2.0)
        self.ledger.append_continuity_event(f"safe_mode:{reason}", 2.0)
        logger.warning(f"Agent entering safe mode: {reason}")

    def _build_response(self, plan: Plan, result: Result,
                        trace_id: str) -> dict[str, Any]:
        """Build a structured response from execution results."""
        if result.status == ResultStatus.SUCCESS:
            return {
                "type": "success",
                "trace_id": trace_id,
                "plan_id": plan.plan_id,
                "result_id": result.result_id,
                "artifacts": result.artifacts,
                "costs": result.costs,
            }
        elif result.status == ResultStatus.ABORTED:
            return {
                "type": "error",
                "trace_id": trace_id,
                "plan_id": plan.plan_id,
                "message": "Plan execution aborted.",
                "errors": result.errors,
                "costs": result.costs,
            }
        else:
            return {
                "type": "partial",
                "trace_id": trace_id,
                "plan_id": plan.plan_id,
                "result_id": result.result_id,
                "artifacts": result.artifacts,
                "errors": result.errors,
                "costs": result.costs,
            }

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        """Return current agent status for observability."""
        return {
            "identity_id": self.identity.id,
            "tick_count": self._tick_count,
            "safe_mode": self._safe_mode,
            "ledger_length": self.ledger.length,
            "ledger_head": self.ledger.head_hash,
            "stakes": self.stakes.to_dict(),
            "narrative": self.identity.narrative_thread[:200],
            "commitments": self.identity.commitments,
            "boundaries": self.identity.boundaries,
        }
