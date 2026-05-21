"""Executor: sandboxed tool runner with evidence bundles.

Every tool call produces an EvidenceBundle (inputs, outputs, timestamps,
tool identity, cost, errors, traces) — even on failure.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable

from mad.models import (
    AutonomyLevel,
    EvidenceBundle,
    Plan,
    PlanStep,
    Result,
    ResultStatus,
    Stakes,
    _new_id,
    _now,
    _hash_dict,
)


class ToolError(Exception):
    pass


class ToolNotRegistered(ToolError):
    pass


class ToolNotPermitted(ToolError):
    pass


@dataclass
class ToolResult:
    success: bool = True
    output: Any = None
    error: str = ""
    cost: float = 0.0


#
# Legacy tool functions (unsandboxed)
#
# Kept for backwards-compat and unit tests that validate basic behavior.
# The Executor uses sandboxed variants scoped to fs_root by default.
#

def noop_tool(_: dict[str, Any]) -> ToolResult:
    return ToolResult(success=True, output={"message": "noop executed"}, cost=0.0)


def read_file_tool(params: dict[str, Any]) -> ToolResult:
    path_str = params.get("path", "")
    if not path_str:
        return ToolResult(success=False, error="No path provided", cost=0.1)
    path = Path(str(path_str))
    if not path.exists():
        return ToolResult(success=False, error=f"File not found: {path}", cost=0.1)
    if not path.is_file():
        return ToolResult(success=False, error=f"Not a file: {path}", cost=0.1)
    try:
        content = path.read_text(errors="replace")
        return ToolResult(success=True, output={"content": content, "path": str(path)}, cost=0.2)
    except Exception as e:
        return ToolResult(success=False, error=str(e), cost=0.1)


def list_dir_tool(params: dict[str, Any]) -> ToolResult:
    path_str = params.get("path", ".")
    path = Path(str(path_str))
    if not path.exists():
        return ToolResult(success=False, error=f"Directory not found: {path}", cost=0.1)
    if not path.is_dir():
        return ToolResult(success=False, error=f"Not a directory: {path}", cost=0.1)
    try:
        entries = sorted(str(e.name) for e in path.iterdir())
        return ToolResult(success=True, output={"entries": entries, "path": str(path)}, cost=0.1)
    except Exception as e:
        return ToolResult(success=False, error=str(e), cost=0.1)


def write_file_tool(params: dict[str, Any]) -> ToolResult:
    path_str = params.get("path", "")
    content = params.get("content", "")
    if not path_str:
        return ToolResult(success=False, error="No path provided", cost=0.1)
    path = Path(str(path_str))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(content))
        return ToolResult(
            success=True,
            output={"path": str(path), "bytes_written": len(str(content))},
            cost=0.5,
        )
    except Exception as e:
        return ToolResult(success=False, error=str(e), cost=0.1)


def _resolve_under_root(root: Path, user_path: str, *, allow_root: bool = False) -> Path:
    """Resolve a user path under root; forbid absolute paths and traversal."""
    raw = (user_path or "").strip()
    if not raw:
        return root if allow_root else Path()
    p = Path(raw)
    if p.is_absolute():
        raise ValueError("absolute_paths_not_allowed")
    resolved = (root / p).resolve()
    root_resolved = root.resolve()
    if resolved == root_resolved:
        if allow_root:
            return resolved
        raise ValueError("path_points_to_root")
    if not str(resolved).startswith(str(root_resolved) + os.sep):
        raise ValueError("path_outside_workspace")
    return resolved


def _make_noop_tool() -> Callable[[dict[str, Any]], ToolResult]:
    return noop_tool


def _make_read_file_tool(root: Path) -> Callable[[dict[str, Any]], ToolResult]:
    def read_file_tool(params: dict[str, Any]) -> ToolResult:
        path_str = str(params.get("path", "") or "")
        if not path_str:
            return ToolResult(success=False, error="No path provided", cost=0.1)
        try:
            path = _resolve_under_root(root, path_str)
        except Exception as e:
            return ToolResult(success=False, error=f"Invalid path: {e}", cost=0.1)
        if not path.exists():
            return ToolResult(success=False, error=f"File not found: {path_str}", cost=0.1)
        if not path.is_file():
            return ToolResult(success=False, error=f"Not a file: {path_str}", cost=0.1)
        try:
            content = path.read_text(errors="replace")
            return ToolResult(
                success=True,
                output={"content": content, "path": str(path.relative_to(root))},
                cost=0.2,
            )
        except Exception as e:
            return ToolResult(success=False, error=str(e), cost=0.1)
    return read_file_tool


def _make_list_dir_tool(root: Path) -> Callable[[dict[str, Any]], ToolResult]:
    def list_dir_tool(params: dict[str, Any]) -> ToolResult:
        path_str = str(params.get("path", ".") or ".")
        try:
            path = _resolve_under_root(root, path_str, allow_root=True)
        except Exception as e:
            return ToolResult(success=False, error=f"Invalid path: {e}", cost=0.1)
        if not path.exists():
            return ToolResult(success=False, error=f"Directory not found: {path_str}", cost=0.1)
        if not path.is_dir():
            return ToolResult(success=False, error=f"Not a directory: {path_str}", cost=0.1)
        try:
            entries = sorted(str(e.name) for e in path.iterdir())
            rel = "." if path == root else str(path.relative_to(root))
            return ToolResult(success=True, output={"entries": entries, "path": rel}, cost=0.1)
        except Exception as e:
            return ToolResult(success=False, error=str(e), cost=0.1)
    return list_dir_tool


def _make_write_file_tool(root: Path) -> Callable[[dict[str, Any]], ToolResult]:
    def write_file_tool(params: dict[str, Any]) -> ToolResult:
        path_str = str(params.get("path", "") or "")
        content = str(params.get("content", "") or "")
        if not path_str:
            return ToolResult(success=False, error="No path provided", cost=0.1)
        try:
            path = _resolve_under_root(root, path_str)
        except Exception as e:
            return ToolResult(success=False, error=f"Invalid path: {e}", cost=0.1)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
            return ToolResult(
                success=True,
                output={"path": str(path.relative_to(root)), "bytes_written": len(content)},
                cost=0.5,
            )
        except Exception as e:
            return ToolResult(success=False, error=str(e), cost=0.1)
    return write_file_tool


class Executor:
    """Sandboxed tool executor that produces evidence bundles for every call."""

    def __init__(
        self,
        stakes: Stakes,
        *,
        fs_root: Path | None = None,
        output_scanner: Callable[[dict[str, Any]], dict[str, bool]] | None = None,
    ) -> None:
        self.stakes = stakes
        self.fs_root = (fs_root or Path.cwd()).resolve()
        self.output_scanner = output_scanner
        self._tools: dict[str, Callable[[dict[str, Any]], ToolResult]] = {
            "noop": _make_noop_tool(),
            "read_file": _make_read_file_tool(self.fs_root),
            "list_dir": _make_list_dir_tool(self.fs_root),
            "write_file": _make_write_file_tool(self.fs_root),
        }
        self._evidence: list[EvidenceBundle] = []

    def register_tool(self, name: str, fn: Callable[[dict[str, Any]], ToolResult]) -> None:
        self._tools[name] = fn

    @property
    def evidence_log(self) -> list[EvidenceBundle]:
        return list(self._evidence)

    def build_governance_evidence(
        self,
        plan: Plan,
        decision: dict[str, Any],
        trace_id: str = "",
    ) -> EvidenceBundle:
        """Build an evidence bundle for governance decisions before execution."""
        start_ts = _now()
        bundle = EvidenceBundle(
            tool_id="governance_gate",
            inputs={"plan": plan.to_dict(), "trace_id": trace_id},
            outputs={"decision": decision},
            sandbox=True,
            operator=self.stakes.to_dict().get("autonomy_level", 1),
            cost=0.0,
        )
        end_ts = _now()
        bundle.timestamps = {"start": start_ts, "end": end_ts}
        bundle.hashes = {
            "input": _hash_dict(bundle.inputs),
            "output": _hash_dict(bundle.outputs),
        }
        self._evidence.append(bundle)
        return bundle

    def execute_plan(self, plan: Plan, abort_on_error: bool = True) -> Result:
        """Execute all steps in a plan, collecting evidence bundles."""
        artifacts: list[dict[str, Any]] = []
        errors: list[str] = []
        evidence_refs: list[str] = []
        total_cost = 0.0
        side_effects: list[str] = []

        for step in plan.steps:
            if not self.stakes.can_use_tools(1):
                budget_bundle = EvidenceBundle(
                    tool_id=step.tool,
                    inputs={
                        "action": step.action,
                        "params": step.params,
                        "description": step.description,
                    },
                    outputs={},
                    sandbox=True,
                    operator=self.stakes.to_dict().get("autonomy_level", 1),
                    cost=0.0,
                    errors=["Budget exceeded before tool execution"],
                )
                budget_bundle.timestamps = {"start": _now(), "end": _now()}
                budget_bundle.hashes = {"input": _hash_dict(budget_bundle.inputs)}
                self._evidence.append(budget_bundle)
                errors.extend(budget_bundle.errors)
                evidence_refs.append(budget_bundle.bundle_id)
                return Result(
                    status=ResultStatus.ABORTED,
                    artifacts=artifacts,
                    costs=total_cost,
                    errors=errors,
                    evidence_refs=evidence_refs,
                    side_effects=side_effects,
                )

            bundle = self._execute_step(step)
            self._evidence.append(bundle)
            evidence_refs.append(bundle.bundle_id)
            total_cost += bundle.cost
            if (
                not self.stakes.can_afford(bundle.cost)
                or not self.stakes.can_spend_tick_budget(bundle.cost)
            ):
                bundle.errors.append("Budget exceeded during tool execution")
            self.stakes.record_tool_call(bundle.cost)

            if bundle.errors:
                errors.extend(bundle.errors)
                if abort_on_error:
                    return Result(
                        status=ResultStatus.ABORTED,
                        artifacts=artifacts,
                        costs=total_cost,
                        errors=errors,
                        evidence_refs=evidence_refs,
                        side_effects=side_effects,
                    )
            else:
                artifacts.append(bundle.outputs)
                if step.tool not in ("noop",):
                    side_effects.append(f"tool:{step.tool}")

        status = ResultStatus.SUCCESS if not errors else ResultStatus.PARTIAL
        return Result(
            status=status,
            artifacts=artifacts,
            costs=total_cost,
            errors=errors,
            evidence_refs=evidence_refs,
            side_effects=side_effects,
        )

    def _execute_step(self, step: PlanStep) -> EvidenceBundle:
        """Execute a single step and produce an evidence bundle."""
        start_ts = _now()
        bundle = EvidenceBundle(
            tool_id=step.tool,
            inputs={"action": step.action, "params": step.params, "description": step.description},
            operator=self.stakes.to_dict().get("autonomy_level", 1),
            sandbox=True,
        )

        if step.tool not in self._tools:
            bundle.errors.append(f"Tool not registered: {step.tool}")
            bundle.timestamps = {"start": start_ts, "end": _now()}
            bundle.hashes = {"input": _hash_dict(bundle.inputs)}
            return bundle

        try:
            tool_fn = self._tools[step.tool]
            result = tool_fn(step.params)
            bundle.outputs = result.output if result.output else {}
            bundle.cost = result.cost
            if not result.success:
                bundle.errors.append(result.error)
            elif self.output_scanner is not None and isinstance(bundle.outputs, dict) and bundle.outputs:
                anomalies = self.output_scanner(bundle.outputs)
                if anomalies:
                    bundle.outputs = dict(bundle.outputs)
                    bundle.outputs["_anomalies"] = anomalies
                    # Treat exfil signals in tool outputs as hard-stop.
                    if anomalies.get("data_exfil", False):
                        bundle.errors.append("Data exfiltration pattern detected in tool output")
        except Exception as e:
            bundle.errors.append(f"Tool execution error: {e}")
            bundle.cost = 0.1

        end_ts = _now()
        bundle.timestamps = {"start": start_ts, "end": end_ts}
        bundle.hashes = {
            "input": _hash_dict(bundle.inputs),
            "output": _hash_dict(bundle.outputs),
        }
        return bundle
