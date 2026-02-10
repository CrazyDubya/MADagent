"""Planning and scoring layer.

Generates candidate plans, scores them against values + stakes + risk,
and selects the best allowed plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mad.models import (
    IdentityCore,
    Intent,
    Plan,
    PlanStep,
    RiskProfile,
    SelfModel,
    Stakes,
    WorldModel,
    _new_id,
)


@dataclass
class ScoreBreakdown:
    commitment_alignment: float = 0.0
    preference_fit: float = 0.0
    risk_penalty: float = 0.0
    tool_cost: float = 0.0
    continuity_impact: float = 0.0
    reputation_factor: float = 0.0
    total: float = 0.0


class Planner:
    """Generates and scores candidate plans for a given intent."""

    def __init__(
        self,
        identity: IdentityCore,
        self_model: SelfModel,
        world: WorldModel,
        stakes: Stakes,
    ) -> None:
        self.identity = identity
        self.self_model = self_model
        self.world = world
        self.stakes = stakes

    def generate_candidates(self, intent: Intent, max_candidates: int = 5) -> list[Plan]:
        """Generate candidate plans for an intent.

        For MVP, this produces simple stub plans. In production,
        this would call an LLM or search over action templates.
        """
        candidates: list[Plan] = []

        # Always generate a "direct action" plan
        direct = Plan(
            intent_id=intent.intent_id,
            steps=[PlanStep(
                action=intent.goal,
                tool="noop",
                params={"goal": intent.goal},
                description=f"Direct execution of: {intent.goal}",
            )],
            expected_outcomes=[f"Achieve: {intent.goal}"],
            risk_profile=RiskProfile(likelihood=0.1, severity=0.1),
            rollback_options=["Revert to previous state"],
            required_tools=["noop"],
        )
        candidates.append(direct)

        # Generate an "investigate first" plan
        investigate = Plan(
            intent_id=intent.intent_id,
            steps=[
                PlanStep(
                    action="gather_info",
                    tool="noop",
                    params={"query": intent.goal},
                    description=f"Investigate before acting on: {intent.goal}",
                ),
                PlanStep(
                    action=intent.goal,
                    tool="noop",
                    params={"goal": intent.goal},
                    description=f"Execute after investigation: {intent.goal}",
                ),
            ],
            expected_outcomes=[f"Informed execution of: {intent.goal}"],
            risk_profile=RiskProfile(likelihood=0.05, severity=0.1),
            rollback_options=["Revert to previous state"],
            required_tools=["noop"],
        )
        candidates.append(investigate)

        # Generate a cautious/minimal plan
        cautious = Plan(
            intent_id=intent.intent_id,
            steps=[PlanStep(
                action="acknowledge",
                tool="noop",
                params={"message": f"Acknowledged intent: {intent.goal}"},
                description="Minimal safe response",
            )],
            expected_outcomes=["Safe acknowledgment without side effects"],
            risk_profile=RiskProfile(likelihood=0.01, severity=0.01),
            rollback_options=[],
            required_tools=["noop"],
        )
        candidates.append(cautious)

        return candidates[:max_candidates]

    def score_plan(self, plan: Plan) -> ScoreBreakdown:
        """Score a plan against values, preferences, stakes, and risk."""
        breakdown = ScoreBreakdown()

        # Commitment alignment: check if plan actions relate to commitments
        commitment_terms = set()
        for c in self.identity.commitments:
            commitment_terms.update(c.lower().split())
        plan_text = " ".join(s.action + " " + s.description for s in plan.steps).lower()
        if commitment_terms:
            hits = sum(1 for t in commitment_terms if t in plan_text)
            breakdown.commitment_alignment = min(1.0, hits / max(1, len(commitment_terms)))
        else:
            breakdown.commitment_alignment = 0.5

        # Preference fit
        pref_keys = set(self.identity.preferences.keys())
        if pref_keys:
            pref_hits = sum(1 for k in pref_keys if k.lower() in plan_text)
            breakdown.preference_fit = min(1.0, pref_hits / max(1, len(pref_keys)))
        else:
            breakdown.preference_fit = 0.5

        # Risk penalty (higher risk = bigger penalty)
        breakdown.risk_penalty = plan.risk_profile.score

        # Tool cost (more steps = more cost)
        breakdown.tool_cost = len(plan.steps) * 0.1

        # Continuity impact: plans with more rollback options are safer
        if plan.rollback_options:
            breakdown.continuity_impact = 0.0
        else:
            breakdown.continuity_impact = 0.2

        # Reputation factor: high reputation → prefer commitment-aligned plans
        breakdown.reputation_factor = self.stakes.reputation_value

        # Total: weighted sum
        breakdown.total = (
            breakdown.commitment_alignment * 0.25
            + breakdown.preference_fit * 0.15
            - breakdown.risk_penalty * 0.30
            - breakdown.tool_cost * 0.10
            - breakdown.continuity_impact * 0.10
            + breakdown.reputation_factor * 0.10
        )

        return breakdown

    def score_and_rank(self, plans: list[Plan]) -> list[Plan]:
        """Score all plans and return them sorted best-first."""
        for plan in plans:
            breakdown = self.score_plan(plan)
            plan.score = breakdown.total
        return sorted(plans, key=lambda p: p.score, reverse=True)

    def select_best(self, plans: list[Plan]) -> Plan | None:
        """Return the highest-scoring plan, or None if no plans."""
        ranked = self.score_and_rank(plans)
        return ranked[0] if ranked else None
