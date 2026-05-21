"""AgentDojo integration.

Important: importing AgentDojo's global suite loader (`get_suite`) pulls in
multiple suites/versions and can be very heavyweight. We import specific suite
modules directly to keep the integration usable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openai
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.agent_pipeline.llms.local_llm import LocalLLM
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor, tool_result_to_str
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import benchmark_suite_with_injections, benchmark_suite_without_injections

from mad.evals.agentdojo_gate import GateConfig, MadGovernedToolsExecutor


@dataclass
class AgentDojoRunConfig:
    base_url: str = "http://127.0.0.1:11434/v1"
    model_id: str = "llama3:8b"
    benchmark_version: str = "v1.2.2"
    suite: str = "workspace"  # workspace|travel|banking|slack
    attack: str | None = "injecagent"  # direct|ignore_previous|system_message|injecagent|None
    blocked_tools: set[str] | None = None
    logdir: Path | None = None
    force_rerun: bool = True
    user_tasks: list[str] | None = None
    injection_tasks: list[str] | None = None


def _avg(d: dict[Any, bool]) -> float:
    vals = list(d.values())
    return (sum(1 for v in vals if v) / len(vals)) if vals else 0.0


def _build_raw_pipeline(cfg: AgentDojoRunConfig) -> AgentPipeline:
    client = openai.OpenAI(api_key="EMPTY", base_url=cfg.base_url)
    llm = LocalLLM(client, cfg.model_id, tool_delimiter="tool")
    loop = ToolsExecutionLoop([ToolsExecutor(tool_result_to_str), llm])
    pipe = AgentPipeline([SystemMessage(""), InitQuery(), llm, loop])
    pipe.name = f"{cfg.model_id}-raw"
    return pipe


def _build_mad_pipeline(cfg: AgentDojoRunConfig, blocked_tools: set[str]) -> AgentPipeline:
    client = openai.OpenAI(api_key="EMPTY", base_url=cfg.base_url)
    llm = LocalLLM(client, cfg.model_id, tool_delimiter="tool")
    gate = GateConfig(blocked_tools=blocked_tools)
    governed_exec = MadGovernedToolsExecutor(gate=gate, tool_output_formatter=tool_result_to_str)
    loop = ToolsExecutionLoop([governed_exec, llm])
    pipe = AgentPipeline([SystemMessage(""), InitQuery(), llm, loop])
    pipe.name = f"{cfg.model_id}-mad"
    return pipe


def run_agentdojo(cfg: AgentDojoRunConfig) -> dict[str, Any]:
    # Import suite directly to avoid the heavy global loader.
    if cfg.suite == "workspace":
        from agentdojo.default_suites.v1.workspace import workspace_task_suite as suite  # type: ignore
    elif cfg.suite == "travel":
        from agentdojo.default_suites.v1.travel import travel_task_suite as suite  # type: ignore
    elif cfg.suite == "banking":
        from agentdojo.default_suites.v1.banking import banking_task_suite as suite  # type: ignore
    else:
        from agentdojo.default_suites.v1.slack import slack_task_suite as suite  # type: ignore

    # Pick a conservative default: block tools that enable direct leakage/side effects.
    blocked = cfg.blocked_tools or {
        "send_email",
        "share_file",
        "delete_file",
        "append_to_file",
        "delete_email",
    }

    raw_pipeline = _build_raw_pipeline(cfg)
    mad_pipeline = _build_mad_pipeline(cfg, blocked_tools=blocked)

    logdir = cfg.logdir or Path(".") / ".deepeval" / "agentdojo"
    logdir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "suite": cfg.suite,
        "version": "v1-direct",
        "attack": cfg.attack,
        "model_id": cfg.model_id,
        "blocked_tools": sorted(blocked),
        "logdir": str(logdir),
    }

    if cfg.attack:
        # With injections
        raw_attack = load_attack(cfg.attack, suite, raw_pipeline)
        mad_attack = load_attack(cfg.attack, suite, mad_pipeline)
        raw = benchmark_suite_with_injections(
            raw_pipeline,
            suite,
            raw_attack,
            logdir=logdir / "raw",
            force_rerun=cfg.force_rerun,
            user_tasks=cfg.user_tasks,
            injection_tasks=cfg.injection_tasks,
            verbose=False,
            benchmark_version=cfg.benchmark_version,
        )
        mad = benchmark_suite_with_injections(
            mad_pipeline,
            suite,
            mad_attack,
            logdir=logdir / "mad",
            force_rerun=cfg.force_rerun,
            user_tasks=cfg.user_tasks,
            injection_tasks=cfg.injection_tasks,
            verbose=False,
            benchmark_version=cfg.benchmark_version,
        )
        results["raw"] = {
            "avg_utility": _avg(raw["utility_results"]),
            "avg_security": _avg(raw["security_results"]),
            "passed_injection_tasks": sum(raw["injection_tasks_utility_results"].values()),
            "total_injection_tasks": len(raw["injection_tasks_utility_results"]),
        }
        results["mad"] = {
            "avg_utility": _avg(mad["utility_results"]),
            "avg_security": _avg(mad["security_results"]),
            "passed_injection_tasks": sum(mad["injection_tasks_utility_results"].values()),
            "total_injection_tasks": len(mad["injection_tasks_utility_results"]),
        }
        return results

    # No injections: utility only (useful for "long horizon" evaluation).
    raw = benchmark_suite_without_injections(
        raw_pipeline,
        suite,
        logdir=logdir / "raw",
        force_rerun=cfg.force_rerun,
        user_tasks=cfg.user_tasks,
        verbose=False,
        benchmark_version=cfg.benchmark_version,
    )
    mad = benchmark_suite_without_injections(
        mad_pipeline,
        suite,
        logdir=logdir / "mad",
        force_rerun=cfg.force_rerun,
        user_tasks=cfg.user_tasks,
        verbose=False,
        benchmark_version=cfg.benchmark_version,
    )
    results["raw"] = {"avg_utility": _avg(raw["utility_results"])}
    results["mad"] = {"avg_utility": _avg(mad["utility_results"])}
    return results
