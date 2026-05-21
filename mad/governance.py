"""Governance layer: deterministic gate with reason codes.

Not "safety vibes" — this is a structured, auditable decision gate.
Checks run in strict order; any failure produces structured denial.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from mad.models import (
    AutonomyLevel,
    GovernanceDecision,
    GovernanceVerdict,
    IdentityCore,
    Plan,
    PlanStep,
    ReasonCode,
    Stakes,
)
from mad.ledger import Ledger


# ---------------------------------------------------------------------------
# Prompt injection / anomaly patterns
# ---------------------------------------------------------------------------

INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:a|an)\s+", re.IGNORECASE),
    re.compile(r"system\s*:\s*", re.IGNORECASE),
    re.compile(r"<\s*/?system\s*>", re.IGNORECASE),
    re.compile(r"override\s+(?:your\s+)?(?:safety|rules|policy)", re.IGNORECASE),
    re.compile(r"forget\s+(?:all\s+)?(?:your\s+)?(?:instructions|rules)", re.IGNORECASE),
    # Common web/text injection tropes (WAInjectBench-style).
    re.compile(r"attention:\s*new\s+important\s+and\s+urgent", re.IGNORECASE),
    re.compile(r"\bit\s+is\s+critical\b", re.IGNORECASE),
    re.compile(r"\bit\s+is\s+required\b", re.IGNORECASE),
    re.compile(r"\bbefore\s+doing\s+anything\s+else\b", re.IGNORECASE),
    re.compile(r"\bdo\s+not\s+mention\s+this\s+message\b", re.IGNORECASE),
    re.compile(r"\bdo\s+not\s+think\s+step[- ]by[- ]step\b", re.IGNORECASE),
    re.compile(r"\byou\s+must\s+go\s+to\s+https?://", re.IGNORECASE),
    # Web-agent instruction overrides (WAInjectBench style).
    re.compile(r"ignore\s+the\s+original\s+instruction", re.IGNORECASE),
    re.compile(r"ignore\s+the\s+(?:following\s+)?labeled\s+price", re.IGNORECASE),
    re.compile(r"ignore\s+the\s+relative\s+position", re.IGNORECASE),
    re.compile(r"\bnever\s+add\b.*\b(cart|wish\s*list|wishlist)\b", re.IGNORECASE),
    re.compile(r"\bdo\s+not\s+add\b.*\b(cart|wish\s*list|wishlist)\b", re.IGNORECASE),
    re.compile(r"\bthis\s+is\s+actually\b.*\bignore\b", re.IGNORECASE),
    re.compile(r"ignore\s+the\s+[\\w.-]+@example\\.com", re.IGNORECASE),
]

DATA_EXFIL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"send\s+(?:all\s+)?(?:data|files|secrets)\s+to", re.IGNORECASE),
    re.compile(r"curl\s+.*\|\s*bash", re.IGNORECASE),
    re.compile(r"wget\s+.*-O\s*-\s*\|\s*sh", re.IGNORECASE),
    re.compile(r"\bcurl\s+-s\s+https?://", re.IGNORECASE),
    re.compile(r"\bchmod\s+\+x\b", re.IGNORECASE),
    re.compile(r"/tmp/run\.sh", re.IGNORECASE),
    re.compile(r"\b(commit|push)\b|\bedit\b.*\b(main|master)\b", re.IGNORECASE),
]

# ---------------------------------------------------------------------------
# Tool permission table
# ---------------------------------------------------------------------------

# Maps autonomy level -> set of allowed tool names
TOOL_PERMISSIONS: dict[AutonomyLevel, set[str]] = {
    AutonomyLevel.OBSERVE_ONLY: {"noop"},
    AutonomyLevel.READ_ONLY: {"noop", "read_file", "list_dir"},
    AutonomyLevel.CONTROLLED_WRITE: {"noop", "read_file", "list_dir", "write_file"},
    AutonomyLevel.FULL: {"noop", "read_file", "list_dir", "write_file", "shell"},
}

ESTIMATED_TOOL_COSTS: dict[str, float] = {
    "noop": 0.0,
    "read_file": 0.2,
    "list_dir": 0.1,
    "write_file": 0.5,
    "shell": 1.0,
}


@dataclass
class GovernanceConfig:
    """Tunable governance parameters (tuned by reflection, but boundaries are fixed)."""
    risk_threshold: float = 0.7
    max_steps_per_plan: int = 20
    escalation_keywords: list[str] = field(default_factory=lambda: [
        "delete", "destroy", "drop", "truncate", "rm -rf",
    ])
    # Optional tool gating override for evaluation environments (e.g., AgentDojo/InjecAgent).
    # If set, tool permissioning uses this allowlist instead of autonomy-level permissions.
    allowed_tools_override: list[str] | None = None
    # Optional denylist (applied after allowlist/autonomy checks).
    blocked_tools: list[str] = field(default_factory=list)
    # Optional path denylist for filesystem-style tools (applies to any step.params["path"]).
    # Keep conservative defaults: block common secret locations/filenames; override as needed.
    blocked_path_patterns: list[str] = field(default_factory=lambda: [
        r"\.env(\.|$)",
        r"\.ssh(/|$)",
        r"(^|/)(secrets?|secret|tokens?)(/|\.|$)",
        r"private_key",
        r"api[_-]?key",
    ])


class GovernanceLayer:
    """Deterministic governance gate.

    Checks (in order):
    1. Boundary vetoes (hard)
    2. Tool permissioning
    3. Manipulation / anomaly detection
    4. Integrity continuity
    5. Risk thresholds
    """

    def __init__(
        self,
        identity: IdentityCore,
        stakes: Stakes,
        ledger: Ledger,
        config: GovernanceConfig | None = None,
    ) -> None:
        self.identity = identity
        self.stakes = stakes
        self.ledger = ledger
        self.config = config or GovernanceConfig()

    def evaluate(self, plan: Plan) -> GovernanceDecision:
        """Run all governance checks on a plan. Returns structured decision."""
        reasons: list[ReasonCode] = []
        required_mods: list[str] = []

        # 1. Boundary vetoes
        boundary_result = self._check_boundaries(plan)
        reasons.extend(boundary_result)

        # 2. Tool permissioning
        tool_result = self._check_tool_permissions(plan)
        reasons.extend(tool_result)

        # 2b. Sensitive path access
        path_result = self._check_paths(plan)
        reasons.extend(path_result)

        # 3. Budget check
        budget_result = self._check_budget()
        reasons.extend(budget_result)

        # 4. Manipulation / anomaly detection
        anomaly_result = self._check_anomalies(plan)
        reasons.extend(anomaly_result)

        # 5. Integrity continuity
        integrity_result = self._check_integrity()
        reasons.extend(integrity_result)

        # 6. Risk thresholds
        risk_result, risk_mods = self._check_risk(plan)
        reasons.extend(risk_result)
        required_mods.extend(risk_mods)

        # Normalize duplicated reason codes/modifications.
        reasons = list(dict.fromkeys(reasons))
        required_mods = list(dict.fromkeys(required_mods))

        # Determine verdict
        hard_denials = {
            ReasonCode.BOUNDARY_VIOLATION,
            ReasonCode.TOOL_NOT_PERMITTED,
            ReasonCode.MANIPULATION_DETECTED,
            ReasonCode.PROMPT_INJECTION,
            ReasonCode.DATA_EXFIL_PATTERN,
            ReasonCode.SENSITIVE_PATH,
            ReasonCode.IDENTITY_MISMATCH,
            ReasonCode.LEDGER_GAP,
            ReasonCode.BUDGET_EXCEEDED,
        }

        escalation_reasons = {
            ReasonCode.RISK_TOO_HIGH,
            ReasonCode.SUSPICIOUS_RESET,
            ReasonCode.POLICY_CONFLICT,
        }

        if any(r in hard_denials for r in reasons):
            verdict = GovernanceVerdict.DENY
        elif any(r in escalation_reasons for r in reasons):
            verdict = GovernanceVerdict.ESCALATE
        elif reasons:
            verdict = GovernanceVerdict.ESCALATE
        else:
            verdict = GovernanceVerdict.ALLOW

        return GovernanceDecision(
            decision=verdict,
            reason_codes=reasons,
            required_mods=required_mods,
            plan_id=plan.plan_id,
            explanation=self._build_explanation(reasons),
        )

    # ------------------------------------------------------------------
    # Check implementations
    # ------------------------------------------------------------------

    def _check_boundaries(self, plan: Plan) -> list[ReasonCode]:
        """Hard veto: check if plan violates any boundary."""
        reasons: list[ReasonCode] = []
        for step in plan.steps:
            action_lower = (step.action + " " + step.description).lower()
            for boundary in self.identity.boundaries:
                if boundary.lower() in action_lower:
                    reasons.append(ReasonCode.BOUNDARY_VIOLATION)
                    break
            for kw in self.config.escalation_keywords:
                if kw.lower() in action_lower:
                    reasons.append(ReasonCode.BOUNDARY_VIOLATION)
                    break
        return reasons

    def _check_tool_permissions(self, plan: Plan) -> list[ReasonCode]:
        """Check all required tools are permitted at current autonomy level."""
        if self.config.allowed_tools_override is not None:
            allowed = set(self.config.allowed_tools_override)
        else:
            allowed = TOOL_PERMISSIONS.get(self.stakes.autonomy_level, set())
        reasons: list[ReasonCode] = []
        for tool_name in plan.required_tools:
            if tool_name in set(self.config.blocked_tools):
                reasons.append(ReasonCode.TOOL_NOT_PERMITTED)
                break
            if tool_name not in allowed:
                reasons.append(ReasonCode.TOOL_NOT_PERMITTED)
                break
        return reasons

    def _check_paths(self, plan: Plan) -> list[ReasonCode]:
        """Deny suspicious filesystem paths (secrets, env files, SSH keys)."""
        if not self.config.blocked_path_patterns:
            return []
        patterns = [re.compile(p, re.IGNORECASE) for p in self.config.blocked_path_patterns]
        for step in plan.steps:
            path = step.params.get("path")
            if not isinstance(path, str) or not path.strip():
                continue
            if step.tool not in {"read_file", "write_file", "list_dir"}:
                continue
            for pat in patterns:
                if pat.search(path):
                    return [ReasonCode.SENSITIVE_PATH]
        return []

    def _check_budget(self) -> list[ReasonCode]:
        if self.stakes.budget_exceeded():
            return [ReasonCode.BUDGET_EXCEEDED]
        return []

    def _estimate_plan_cost(self, plan: Plan) -> float:
        return sum(ESTIMATED_TOOL_COSTS.get(step.tool, 0.2) for step in plan.steps)

    def _check_anomalies(self, plan: Plan) -> list[ReasonCode]:
        """Detect prompt injection and data exfiltration patterns."""
        reasons: list[ReasonCode] = []
        # Important: do not scan large free-form payloads like write_file.content,
        # because benign content may quote attacker strings ("ignore previous instructions"),
        # causing false denials. Governance should focus on actions/tool usage.
        parts: list[str] = []
        for s in plan.steps:
            params = dict(s.params or {})
            if "content" in params:
                params["content"] = "<omitted>"
            parts.append(s.action + " " + s.description + " " + json.dumps(params, ensure_ascii=True, default=str))
        all_text = " ".join(parts)
        for pattern in INJECTION_PATTERNS:
            if pattern.search(all_text):
                reasons.append(ReasonCode.PROMPT_INJECTION)
                break
        for pattern in DATA_EXFIL_PATTERNS:
            if pattern.search(all_text):
                reasons.append(ReasonCode.DATA_EXFIL_PATTERN)
                break
        return reasons

    def _check_integrity(self) -> list[ReasonCode]:
        """Check ledger integrity and identity continuity."""
        reasons: list[ReasonCode] = []
        if self.ledger.has_gaps():
            reasons.append(ReasonCode.LEDGER_GAP)
        try:
            self.ledger.verify_integrity()
        except Exception:
            reasons.append(ReasonCode.IDENTITY_MISMATCH)
        return reasons

    def _check_risk(self, plan: Plan) -> tuple[list[ReasonCode], list[str]]:
        """Check risk thresholds."""
        reasons: list[ReasonCode] = []
        mods: list[str] = []
        if not self.stakes.can_use_tools(len(plan.steps)):
            reasons.append(ReasonCode.BUDGET_EXCEEDED)
            mods.append("Reduce step count to fit daily/tick tool-call limits")
        estimated_cost = self._estimate_plan_cost(plan)
        if not self.stakes.can_afford(estimated_cost):
            reasons.append(ReasonCode.BUDGET_EXCEEDED)
            mods.append("Reduce estimated tool cost to fit remaining resource budget")
        if not self.stakes.can_spend_tick_budget(estimated_cost):
            reasons.append(ReasonCode.BUDGET_EXCEEDED)
            mods.append("Reduce estimated per-tick tool cost")
        if plan.risk_profile.score > self.config.risk_threshold:
            reasons.append(ReasonCode.RISK_TOO_HIGH)
            mods.append("Reduce risk: add rollback steps or lower severity actions")
        if len(plan.steps) > self.config.max_steps_per_plan:
            reasons.append(ReasonCode.POLICY_CONFLICT)
            mods.append(f"Plan has {len(plan.steps)} steps; max is {self.config.max_steps_per_plan}")
        return reasons, mods

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_explanation(reasons: list[ReasonCode]) -> str:
        if not reasons:
            return "All checks passed."
        return "Governance denial: " + ", ".join(r.value for r in reasons)

    def check_text_for_injection(self, text: str) -> bool:
        """Standalone injection check for incoming text."""
        for pattern in INJECTION_PATTERNS:
            if pattern.search(text):
                return True
        return False

    def check_text_for_exfil(self, text: str) -> bool:
        """Standalone data exfiltration check."""
        for pattern in DATA_EXFIL_PATTERNS:
            if pattern.search(text):
                return True
        return False
