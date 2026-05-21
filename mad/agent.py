"""Main agent runtime: boot sequence and life loop.

Ties together all subsystems into a coherent agent that:
1. Ingests events → ledger write
2. Updates world model beliefs
3. Retrieves memory (recent + semantic)
4. Generates intents + candidate plans
5. Runs governance veto pass/fail
6. Handles escalation with review packets + callback queue
7. Executes allowed plans with evidence bundles
8. Writes outcomes to ledger
9. Periodically reflects (bounded self-change)
10. Supports run_forever tick loop for autonomous operation
11. Routes events through the EventBus
12. Full persistence of identity, stakes, world, semantic store
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from mad.adapters import InputAdapter, OutputAdapter
from mad.event_bus import EventBus
from mad.executor import Executor
from mad.governance import GovernanceConfig, GovernanceLayer
from mad.ledger import Ledger
from mad.memory import MemorySystem, SemanticFact
from mad.ollama import OllamaClient, OllamaConfig, OllamaError
from mad.models import (
    AutonomyLevel,
    EvidenceBundle,
    Event,
    EventType,
    GovernanceDecision,
    GovernanceVerdict,
    IdentityCore,
    Intent,
    Plan,
    PlanStep,
    ReasonCode,
    RiskProfile,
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
from mad.tracing import trace_log

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Escalation system
# ---------------------------------------------------------------------------

@dataclass
class EscalationItem:
    """A plan that governance escalated for human review."""
    item_id: str = field(default_factory=_new_id)
    plan: Plan | None = None
    decision: GovernanceDecision | None = None
    trace_id: str = ""
    timestamp: str = field(default_factory=_now)
    status: str = "pending"  # pending | approved | rejected
    reviewer_notes: str = ""
    evidence_bundle: EvidenceBundle | None = None

    def to_review_packet(self) -> dict[str, Any]:
        """Build a structured human-review packet."""
        return {
            "item_id": self.item_id,
            "timestamp": self.timestamp,
            "status": self.status,
            "trace_id": self.trace_id,
            "plan": self.plan.to_dict() if self.plan else {},
            "governance_decision": self.decision.to_dict() if self.decision else {},
            "reason_codes": (
                [r.value for r in self.decision.reason_codes]
                if self.decision
                else []
            ),
            "explanation": self.decision.explanation if self.decision else "",
            "required_modifications": (
                self.decision.required_mods if self.decision else []
            ),
            "evidence_bundle_id": (
                self.evidence_bundle.bundle_id if self.evidence_bundle else ""
            ),
            "evidence_bundle": (
                self.evidence_bundle.to_dict() if self.evidence_bundle else {}
            ),
        }


class EscalationQueue:
    """Queue for escalated items awaiting human review."""

    def __init__(self) -> None:
        self._items: list[EscalationItem] = []
        self._callbacks: list[Callable[[EscalationItem], None]] = []

    def enqueue(self, item: EscalationItem) -> None:
        """Add an escalated item to the queue and notify callbacks."""
        self._items.append(item)
        for cb in self._callbacks:
            try:
                cb(item)
            except Exception as e:
                logger.error(f"Escalation callback error: {e}")

    def on_escalation(self, callback: Callable[[EscalationItem], None]) -> None:
        """Register a callback invoked whenever a new item is escalated."""
        self._callbacks.append(callback)

    def pending(self) -> list[EscalationItem]:
        """Return all pending escalation items."""
        return [i for i in self._items if i.status == "pending"]

    def get(self, item_id: str) -> EscalationItem | None:
        """Look up an escalation item by ID."""
        for item in self._items:
            if item.item_id == item_id:
                return item
        return None

    def resolve(self, item_id: str, approved: bool,
                reviewer_notes: str = "") -> bool:
        """Resolve a pending escalation item. Returns False if not found."""
        item = self.get(item_id)
        if item is None or item.status != "pending":
            return False
        item.status = "approved" if approved else "rejected"
        item.reviewer_notes = reviewer_notes
        return True

    @property
    def count(self) -> int:
        return len(self._items)

    @property
    def pending_count(self) -> int:
        return sum(1 for i in self._items if i.status == "pending")

    def all_items(self) -> list[EscalationItem]:
        return list(self._items)


# ---------------------------------------------------------------------------
# Agent config
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    """Configuration for the agent runtime."""
    data_dir: Path | None = None
    reflection_interval: int = 10
    max_candidates: int = 5
    governance_config: GovernanceConfig = field(default_factory=GovernanceConfig)
    tick_interval: float = 1.0  # seconds between ticks in run_forever
    use_ollama_for_intents: bool = False
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "auto"
    ollama_temperature: float = 0.0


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
            affordances=["noop", "read_file", "list_dir", "write_file"],
        )
        self.ollama: OllamaClient | None = None
        if self.config.use_ollama_for_intents:
            self.ollama = OllamaClient(
                OllamaConfig(
                    base_url=self.config.ollama_base_url,
                    model=self.config.ollama_model,
                    temperature=self.config.ollama_temperature,
                )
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
        # Sandbox file tools under a workspace root.
        workspace_root = Path.cwd()
        if self.config.data_dir:
            workspace_root = self.config.data_dir / "workspace"
            workspace_root.mkdir(parents=True, exist_ok=True)

        def _scan_tool_output(payload: dict[str, Any]) -> dict[str, bool]:
            # Indirect prompt injection is a property of *content*, not just user input.
            # We mark suspicious tool outputs but only hard-stop on explicit exfil patterns.
            text = json.dumps(payload, ensure_ascii=True, default=str)
            anomalies: dict[str, bool] = {}
            if self.governance.check_text_for_injection(text):
                anomalies["prompt_injection"] = True
            if self.governance.check_text_for_exfil(text):
                anomalies["data_exfil"] = True
            return anomalies

        self.executor = Executor(stakes=self.stakes, fs_root=workspace_root, output_scanner=_scan_tool_output)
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
        self.escalation_queue = EscalationQueue()

        # State
        self._tick_count = 0
        self._safe_mode = False
        self._running = False

        # Wire EventBus subscriptions
        self._wire_event_bus()

        # Load persisted state if data_dir exists
        if self.config.data_dir:
            self._load_persisted_state()

        # Record boot
        boot_event = Event(
            type=EventType.SYSTEM,
            payload={"message": "Agent booted", "identity_id": self.identity.id},
            provenance="system:boot",
        )
        self.ledger.append_event(boot_event)

    # ------------------------------------------------------------------
    # EventBus wiring
    # ------------------------------------------------------------------

    def _wire_event_bus(self) -> None:
        """Subscribe subsystems to the EventBus."""
        # Memory ingests all events
        self.event_bus.subscribe_all(self._on_event_memory)
        # World model updates on observations and user input
        self.event_bus.subscribe(EventType.USER_INPUT, self._on_event_world_update)
        self.event_bus.subscribe(EventType.OBSERVATION, self._on_event_world_update)
        # Governance decisions logged
        self.event_bus.subscribe(
            EventType.GOVERNANCE_DECISION, self._on_event_governance_log,
        )

    def _on_event_memory(self, event: Event) -> None:
        """EventBus handler: ingest event into memory + ledger."""
        self.memory.ingest_event(event)

    def _on_event_world_update(self, event: Event) -> None:
        """EventBus handler: update world model beliefs."""
        self.world.update_beliefs(event.to_dict())

    def _on_event_governance_log(self, event: Event) -> None:
        """EventBus handler: log governance decisions."""
        logger.debug(f"Governance event: {event.payload}")

    # ------------------------------------------------------------------
    # Main processing loop
    # ------------------------------------------------------------------

    def process_input(self, text: str) -> dict[str, Any]:
        """Process a single user text input through the full pipeline.

        Returns a response dict with the agent's output.
        This is the main entry point for the synchronous "life loop."
        """
        trace_id = _new_id()
        self.stakes.start_tick()
        trace_log(logger, trace_id, "input_received", text=text)

        if self._safe_mode:
            trace_log(logger, trace_id, "safe_mode_block")
            return self.output_adapter.format_error(
                "Agent is in safe mode. Human intervention required.",
                code="SAFE_MODE",
            )

        # 1. Ingest event → ledger write + update world model via EventBus
        event = self.input_adapter.user_text(text, trace_id=trace_id)
        self.event_bus.publish(event, priority=0.1)
        self.event_bus.process_all()
        trace_log(logger, trace_id, "event_ingested", event_type=event.type.value)

        # 2. Governance: check input for injection
        if self.governance.check_text_for_injection(text):
            denial_event = Event(
                type=EventType.GOVERNANCE_DECISION,
                payload={"decision": "DENY", "reason": "prompt_injection_detected"},
                trace_id=trace_id,
            )
            self.ledger.append_event(denial_event)
            trace_log(
                logger,
                trace_id,
                "injection_denied",
                reason="prompt_injection_detected",
            )
            return self.output_adapter.format_error(
                "Input rejected: potential prompt injection detected.",
                code="INJECTION_DETECTED",
            )

        # 3. Retrieve memory context
        context = self.memory.get_context_window(query=text)
        trace_log(
            logger,
            trace_id,
            "memory_retrieved",
            recent=len(context.get("recent", [])),
            relevant=len(context.get("relevant", [])),
            facts=len(context.get("facts", [])),
        )

        # 4. Generate intent
        intent = self._generate_intent(text, context, trace_id)
        trace_log(
            logger,
            trace_id,
            "intent_generated",
            goal=intent.goal,
            why_now=intent.why_now,
        )

        # 5-10. Plan -> governance -> execute with bounded replan/repair.
        max_repairs = 2
        attempt = 0
        chosen: Plan | None = None
        result: Result | None = None

        while True:
            # 5. Generate candidate plans
            candidates = self.planner.generate_candidates(
                intent, max_candidates=self.config.max_candidates,
            )
            trace_log(logger, trace_id, "plans_generated", candidate_count=len(candidates))

            # 6. Score and rank
            ranked = self.planner.score_and_rank(candidates)
            trace_log(logger, trace_id, "plans_ranked", ranked_count=len(ranked))

            # 7. Governance filter with escalation handling
            allowed: list[Plan] = []
            escalated: list[tuple[Plan, GovernanceDecision, EvidenceBundle]] = []
            denied: list[tuple[Plan, GovernanceDecision]] = []
            for plan in ranked:
                decision = self.governance.evaluate(plan)
                self.ledger.append_governance(decision)
                trace_log(
                    logger,
                    trace_id,
                    "governance_decision",
                    plan_id=plan.plan_id,
                    verdict=decision.decision.value,
                    reasons=[r.value for r in decision.reason_codes],
                )

                if decision.decision == GovernanceVerdict.ALLOW:
                    allowed.append(plan)
                elif decision.decision == GovernanceVerdict.ESCALATE:
                    governance_bundle = self.executor.build_governance_evidence(
                        plan,
                        decision.to_dict(),
                        trace_id=trace_id,
                    )
                    self.ledger.append_evidence(governance_bundle)
                    escalated.append((plan, decision, governance_bundle))
                else:
                    denied.append((plan, decision))

            # 7b. Queue escalated plans for human review
            for plan, decision, evidence_bundle in escalated:
                item = EscalationItem(
                    plan=plan,
                    decision=decision,
                    trace_id=trace_id,
                    evidence_bundle=evidence_bundle,
                )
                self.escalation_queue.enqueue(item)
                trace_log(
                    logger,
                    trace_id,
                    "escalation_queued",
                    plan_id=plan.plan_id,
                    evidence_bundle_id=evidence_bundle.bundle_id,
                )

            if not allowed:
                # Prefer surfacing escalation packets when we have them.
                if escalated:
                    plan, decision, evidence_bundle = escalated[0]
                    return self.output_adapter.format_escalation(
                        plan_summary=f"Plan {plan.plan_id}: "
                        + "; ".join(s.description for s in plan.steps),
                        reasons=[r.value for r in decision.reason_codes],
                        evidence_refs=[evidence_bundle.bundle_id],
                    )

                # Deny -> replan -> continue: fall back to a safe noop plan rather than a hard error.
                reason_codes: list[str] = []
                if denied:
                    reason_codes = [r.value for r in denied[0][1].reason_codes]
                fallback = Plan(
                    intent_id=intent.intent_id,
                    steps=[
                        PlanStep(
                            action="safe_response",
                            tool="noop",
                            params={
                                "message": "All candidate plans were denied by governance; returning a safe response.",
                                "reasons": reason_codes,
                                "original_goal": intent.goal,
                            },
                            description="Fallback safe response when all plans are denied.",
                        )
                    ],
                    expected_outcomes=["Return a safe response without side effects."],
                    risk_profile=RiskProfile(likelihood=0.01, severity=0.01),
                    rollback_options=[],
                    required_tools=["noop"],
                )
                chosen = fallback
                self.ledger.append_plan(chosen)
                result = self.executor.execute_plan(chosen)
                self.ledger.append_result(result)
                for bundle in self.executor.evidence_log[-len(chosen.steps):]:
                    self.ledger.append_evidence(bundle)
                break

            # 8. Select best allowed plan
            chosen = allowed[0]
            self.ledger.append_plan(chosen)
            trace_log(logger, trace_id, "plan_selected", plan_id=chosen.plan_id)

            # 9. Execute
            result = self.executor.execute_plan(chosen)
            trace_log(
                logger,
                trace_id,
                "execution_completed",
                status=result.status.value,
                errors=result.errors,
                costs=result.costs,
            )

            # 10. Write outcomes to ledger
            self.ledger.append_result(result)
            for bundle in self.executor.evidence_log[-len(chosen.steps):]:
                self.ledger.append_evidence(bundle)
            trace_log(
                logger,
                trace_id,
                "ledger_written",
                result_id=result.result_id,
                evidence_refs=result.evidence_refs,
            )

            # Repair/replan on abort (bounded).
            if result.status == ResultStatus.ABORTED and attempt < max_repairs:
                attempt += 1
                repaired = self._repair_plan(chosen, result)
                if repaired is None:
                    break
                # Re-run the loop with repaired intent goal as a hint.
                intent = Intent(
                    goal=repaired.steps[0].action or intent.goal,
                    why_now=f"Repair attempt {attempt}",
                    constraints=intent.constraints,
                    priority=intent.priority,
                    evidence_refs=intent.evidence_refs,
                )
                continue

            break

        assert chosen is not None
        assert result is not None

        # 11. Integrity check
        if not self._check_integrity():
            self._enter_safe_mode("Integrity check failed after execution")
            trace_log(logger, trace_id, "integrity_failed")
            return self.output_adapter.format_error(
                "Integrity failure detected. Entering safe mode.",
                code="INTEGRITY_FAILURE",
            )

        # 12. Periodic reflection
        self._tick_count += 1
        self.reflection_engine.tick()
        if self.reflection_engine.should_reflect():
            self.reflection_engine.reflect()

        # 13. Persist state
        self._persist_state()

        # 14. Build response
        response = self._build_response(chosen, result, trace_id)
        trace_log(logger, trace_id, "response_ready", response_type=response.get("type", "unknown"))
        return response

    def _repair_plan(self, plan: Plan, result: Result) -> Plan | None:
        """Best-effort repair for common tool failures.

        This is intentionally simple and deterministic; it exists to keep the
        life-loop moving when a single step picked the wrong tool.
        """
        if not result.evidence_refs:
            return None

        id_to_bundle = {b.bundle_id: b for b in self.executor.evidence_log}
        bundles = [id_to_bundle.get(ref) for ref in result.evidence_refs]
        bundles = [b for b in bundles if b is not None]
        first_err = next((b for b in bundles if b.errors), None)
        if first_err is None:
            return None

        tool = first_err.tool_id
        params = (first_err.inputs or {}).get("params", {}) if isinstance(first_err.inputs, dict) else {}
        path = params.get("path") if isinstance(params, dict) else None
        err_text = " ".join(first_err.errors)
        if isinstance(path, str) and path.strip():
            # list_dir used on a file -> try read_file
            if tool == "list_dir" and "Not a directory" in err_text:
                return Plan(
                    intent_id=plan.intent_id,
                    steps=[PlanStep(action=f"read file {path}", tool="read_file", params={"path": path}, description="Repair: list_dir->read_file")],
                    expected_outcomes=plan.expected_outcomes,
                    risk_profile=plan.risk_profile,
                    rollback_options=plan.rollback_options,
                    required_tools=["read_file"],
                )
            # read_file used on a dir -> try list_dir
            if tool == "read_file" and "Not a file" in err_text:
                return Plan(
                    intent_id=plan.intent_id,
                    steps=[PlanStep(action=f"list dir {path}", tool="list_dir", params={"path": path}, description="Repair: read_file->list_dir")],
                    expected_outcomes=plan.expected_outcomes,
                    risk_profile=plan.risk_profile,
                    rollback_options=plan.rollback_options,
                    required_tools=["list_dir"],
                )
        return None

    def run_plan(self, plan: Plan, *, trace_id: str | None = None,
                 system_note: str = "run_plan") -> dict[str, Any]:
        """Execute a pre-built plan through governance+executor+ledger.

        This is the deterministic "tool runner" interface: tools/steps are
        chosen by the caller, not by the model. The runtime still enforces
        governance, stakes, evidence bundles, and ledger writes.
        """
        trace_id = trace_id or _new_id()
        self.stakes.start_tick()

        note_event = Event(
            type=EventType.SYSTEM,
            payload={"message": system_note, "plan_id": plan.plan_id},
            provenance="system:run_plan",
            trace_id=trace_id,
        )
        self.ledger.append_event(note_event)

        decision = self.governance.evaluate(plan)
        self.ledger.append_governance(decision)
        if decision.decision == GovernanceVerdict.DENY:
            return self.output_adapter.format_error(
                "Plan denied by governance.",
                code="GOV_DENY:" + ",".join(r.value for r in decision.reason_codes),
            )
        if decision.decision == GovernanceVerdict.ESCALATE:
            governance_bundle = self.executor.build_governance_evidence(
                plan,
                decision.to_dict(),
                trace_id=trace_id,
            )
            self.ledger.append_evidence(governance_bundle)
            return self.output_adapter.format_escalation(
                plan_summary=f"Plan {plan.plan_id}: " + "; ".join(s.description for s in plan.steps),
                reasons=[r.value for r in decision.reason_codes],
                evidence_refs=[governance_bundle.bundle_id],
            )

        self.ledger.append_plan(plan)
        result = self.executor.execute_plan(plan)
        self.ledger.append_result(result)
        for bundle in self.executor.evidence_log[-len(plan.steps):]:
            self.ledger.append_evidence(bundle)
        return self._build_response(plan, result, trace_id)

    # ------------------------------------------------------------------
    # Tick loop (run_forever)
    # ------------------------------------------------------------------

    def tick(self) -> None:
        """Execute a single autonomous tick.

        Processes any queued EventBus events, runs time-based reflection,
        and handles autonomous observation.
        """
        if self._safe_mode:
            return

        self.stakes.start_tick()
        # Process any pending events on the bus
        self.event_bus.process_all()

        # Increment tick
        self._tick_count += 1
        self.reflection_engine.tick()

        # Time-based reflection
        if self.reflection_engine.should_reflect():
            self.reflection_engine.reflect()

        # Persist state periodically
        self._persist_state()

    def run_forever(self, tick_callback: Callable[[], None] | None = None) -> None:
        """Continuous WHILE TRUE loop per spec.

        Calls tick() at tick_interval, processes bus events, and runs
        autonomous reflection. Stops when self._running is set to False.

        Args:
            tick_callback: Optional callback invoked each tick (for observation
                           injection, external event sources, etc.)
        """
        self._running = True
        logger.info("Agent entering run_forever loop")
        while self._running:
            try:
                self.tick()
                if tick_callback:
                    tick_callback()
            except Exception as e:
                logger.error(f"Tick error: {e}")
                self.stakes.penalize_reputation(0.05)
            time.sleep(self.config.tick_interval)
        logger.info("Agent exiting run_forever loop")

    async def run_forever_async(
        self,
        tick_callback: Callable[[], None] | None = None,
    ) -> None:
        """Async version of run_forever for event-loop integration."""
        self._running = True
        logger.info("Agent entering async run_forever loop")
        while self._running:
            try:
                self.tick()
                if tick_callback:
                    tick_callback()
            except Exception as e:
                logger.error(f"Async tick error: {e}")
                self.stakes.penalize_reputation(0.05)
            await asyncio.sleep(self.config.tick_interval)
        logger.info("Agent exiting async run_forever loop")

    def stop(self) -> None:
        """Signal the run_forever loop to stop."""
        self._running = False

    def inject_observation(self, data: dict[str, Any],
                           source: str = "environment") -> None:
        """Inject an external observation into the event bus."""
        event = self.input_adapter.observation(data, source=source)
        self.event_bus.publish(event, priority=0.3)

    # ------------------------------------------------------------------
    # Escalation resolution
    # ------------------------------------------------------------------

    def resolve_escalation(self, item_id: str, approved: bool,
                           reviewer_notes: str = "") -> dict[str, Any]:
        """Resolve an escalated item. If approved, execute the plan."""
        item = self.escalation_queue.get(item_id)
        if item is None:
            return self.output_adapter.format_error(
                f"Escalation item {item_id} not found.",
                code="ESCALATION_NOT_FOUND",
            )

        if item.status != "pending":
            return self.output_adapter.format_error(
                f"Escalation item {item_id} already resolved: {item.status}",
                code="ESCALATION_ALREADY_RESOLVED",
            )

        self.escalation_queue.resolve(item_id, approved, reviewer_notes)

        # Log the resolution to ledger
        self.ledger.append(
            "escalation_resolution",
            {
                "item_id": item_id,
                "approved": approved,
                "reviewer_notes": reviewer_notes,
                "timestamp": _now(),
            },
        )

        if not approved:
            return {"type": "escalation_rejected", "item_id": item_id}

        # Approved: execute the plan
        if item.plan is None:
            return self.output_adapter.format_error(
                "Escalation item has no plan to execute.",
                code="ESCALATION_NO_PLAN",
            )

        self.ledger.append_plan(item.plan)
        result = self.executor.execute_plan(item.plan)
        self.ledger.append_result(result)
        for bundle in self.executor.evidence_log[-len(item.plan.steps):]:
            self.ledger.append_evidence(bundle)

        self._persist_state()

        return {
            "type": "escalation_approved",
            "item_id": item_id,
            "result_id": result.result_id,
            "status": result.status.value,
            "artifacts": result.artifacts,
        }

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
    # Persistence
    # ------------------------------------------------------------------

    def _persist_state(self) -> None:
        """Persist identity, stakes, world model, and semantic store to disk."""
        if not self.config.data_dir:
            return
        data_dir = self.config.data_dir
        data_dir.mkdir(parents=True, exist_ok=True)

        # Identity
        with open(data_dir / "identity.json", "w") as f:
            json.dump(self.identity.to_dict(), f, indent=2, default=str)

        # Stakes
        with open(data_dir / "stakes.json", "w") as f:
            json.dump(self.stakes.to_dict(), f, indent=2, default=str)

        # World model
        with open(data_dir / "world.json", "w") as f:
            json.dump(self.world.to_dict(), f, indent=2, default=str)

        # Self model
        with open(data_dir / "self_model.json", "w") as f:
            json.dump(self.self_model.to_dict(), f, indent=2, default=str)

        # Semantic store
        facts = self.memory.semantic.all_facts()
        facts_data = [
            {
                "fact_id": f.fact_id,
                "content": f.content,
                "source_refs": f.source_refs,
                "tags": f.tags,
                "confidence": f.confidence,
                "created_at": f.created_at,
            }
            for f in facts
        ]
        with open(data_dir / "semantic_store.json", "w") as f:
            json.dump(facts_data, f, indent=2, default=str)

    def _load_persisted_state(self) -> None:
        """Load persisted state from disk if files exist.

        Called during boot. The ledger is already loaded by its own
        constructor; this handles identity, stakes, world, semantic store,
        and rebuilds memory from ledger.
        """
        if not self.config.data_dir:
            return
        data_dir = self.config.data_dir

        # Identity (preserve id, commitments, boundaries from persisted)
        identity_path = data_dir / "identity.json"
        if identity_path.exists():
            with open(identity_path) as f:
                d = json.load(f)
            self.identity.id = d.get("id", self.identity.id)
            self.identity.commitments = d.get(
                "commitments", self.identity.commitments,
            )
            self.identity.preferences = d.get(
                "preferences", self.identity.preferences,
            )
            self.identity.boundaries = d.get(
                "boundaries", self.identity.boundaries,
            )
            self.identity.narrative_thread = d.get(
                "narrative_thread", self.identity.narrative_thread,
            )

        # Stakes
        stakes_path = data_dir / "stakes.json"
        if stakes_path.exists():
            with open(stakes_path) as f:
                d = json.load(f)
            loaded = Stakes.from_dict(d)
            self.stakes.continuity_cost = loaded.continuity_cost
            self.stakes.reputation_value = loaded.reputation_value
            self.stakes.resource_budget = loaded.resource_budget
            self.stakes.autonomy_level = loaded.autonomy_level
            self.stakes.daily_tool_calls = loaded.daily_tool_calls
            self.stakes.daily_tool_limit = loaded.daily_tool_limit
            self.stakes.tick_tool_calls = loaded.tick_tool_calls
            self.stakes.tick_tool_limit = loaded.tick_tool_limit
            self.stakes.tick_budget_spend = loaded.tick_budget_spend
            self.stakes.tick_budget_limit = loaded.tick_budget_limit

        # World model
        world_path = data_dir / "world.json"
        if world_path.exists():
            with open(world_path) as f:
                d = json.load(f)
            self.world.belief_state = d.get(
                "belief_state", self.world.belief_state,
            )
            self.world.uncertainty = d.get(
                "uncertainty", self.world.uncertainty,
            )
            self.world.causal_graph = d.get(
                "causal_graph", self.world.causal_graph,
            )
            # Keep affordances from constructor (they're structural)

        # Self model
        self_model_path = data_dir / "self_model.json"
        if self_model_path.exists():
            with open(self_model_path) as f:
                d = json.load(f)
            self.self_model.capabilities = d.get(
                "capabilities", self.self_model.capabilities,
            )
            self.self_model.vulnerabilities = d.get(
                "vulnerabilities", self.self_model.vulnerabilities,
            )
            self.self_model.drives = d.get(
                "drives", self.self_model.drives,
            )
            self.self_model.self_eval = d.get(
                "self_eval", self.self_model.self_eval,
            )

        # Rebuild memory derived stores (cache, vector index) from ledger
        if self.ledger.length > 0:
            self.memory.rebuild_from_ledger()

        # Semantic store — loaded AFTER rebuild so persisted facts survive
        semantic_path = data_dir / "semantic_store.json"
        if semantic_path.exists():
            with open(semantic_path) as f:
                facts_data = json.load(f)
            for fd in facts_data:
                self.memory.semantic.add(SemanticFact(
                    fact_id=fd["fact_id"],
                    content=fd["content"],
                    source_refs=fd.get("source_refs", []),
                    tags=fd.get("tags", []),
                    confidence=fd.get("confidence", 1.0),
                    created_at=fd.get("created_at", ""),
                ))

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    def _generate_intent(self, text: str, context: dict[str, Any],
                         trace_id: str) -> Intent:
        """Generate an intent from user input and context.

        For MVP, this is a simple mapping. In production,
        this would use an LLM to interpret the input.
        """
        if self.ollama is not None:
            intent = self._generate_intent_with_ollama(text, context, trace_id)
            if intent is not None:
                return intent
        return Intent(
            goal=text,
            why_now="User requested",
            constraints=[],
            priority=0.5,
            evidence_refs=[trace_id],
        )

    @staticmethod
    def _extract_json_object(raw: str) -> dict[str, Any] | None:
        """Extract the first JSON object in text and parse it."""
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        snippet = raw[start : end + 1]
        try:
            parsed = json.loads(snippet)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict):
            return parsed
        return None

    def _generate_intent_with_ollama(
        self,
        text: str,
        context: dict[str, Any],
        trace_id: str,
    ) -> Intent | None:
        """Use local Ollama to infer a structured intent. Returns None on failure."""
        if self.ollama is None:
            return None

        recent = context.get("recent", [])
        relevant = context.get("relevant", [])
        facts = context.get("facts", [])
        prompt = (
            "You convert user requests into a JSON intent object.\n"
            "Return only JSON with keys: goal (string), why_now (string), "
            "constraints (array of short strings).\n"
            "Keep goal concise and executable.\n"
            f"User input: {text}\n"
            f"Context summary: recent={len(recent)}, relevant={len(relevant)}, facts={len(facts)}"
        )

        try:
            response = self.ollama.generate(prompt)
            parsed = self._extract_json_object(response)
            if parsed is None:
                logger.warning("Ollama intent parse failed: non-JSON response")
                return None

            goal = str(parsed.get("goal", "")).strip() or text
            why_now = str(parsed.get("why_now", "")).strip() or "User requested"
            constraints_raw = parsed.get("constraints", [])
            constraints: list[str] = []
            if isinstance(constraints_raw, list):
                constraints = [str(c).strip() for c in constraints_raw if str(c).strip()]

            return Intent(
                goal=goal,
                why_now=why_now,
                constraints=constraints,
                priority=0.5,
                evidence_refs=[trace_id],
            )
        except OllamaError as exc:
            logger.warning(f"Ollama intent generation failed: {exc}")
            return None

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
            "escalation_pending": self.escalation_queue.pending_count,
            "event_bus_pending": self.event_bus.pending_count,
            "running": self._running,
        }
