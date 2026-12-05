"""Unified 3-Tier Deterministic + Agentic Safety Verification Pipeline."""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from src.core.ledger import AuditLedger
from src.core.models import (
    AuditAction,
    AuditVerdict,
    CallTurn,
    TierResolved,
    ViolationCategory,
)
from src.engine.tier1_deterministic import Tier1DeterministicGuardrail
from src.engine.tier2_semantic import DEFAULT_MODEL_PATH, Tier2SemanticClassifier
from src.engine.tier3_langgraph_auditor import Tier3LangGraphAuditor

class SafetyVerificationEngine:
    """Orchestrates Tier 1 -> Tier 2 -> Tier 3 verification and idempotent ledger persistence."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        ledger: AuditLedger | None = None,
    ) -> None:
        self.ledger = ledger or AuditLedger()
        self.tier1 = Tier1DeterministicGuardrail()
        self.tier2 = Tier2SemanticClassifier(model_path=model_path)
        self.tier3 = Tier3LangGraphAuditor(
            ledger=self.ledger,
            tier1=self.tier1,
            tier2=self.tier2,
        )
        self._metrics_lock = threading.RLock()
        self._latencies_ms: deque[float] = deque(maxlen=100_000)
        self._started_at = time.time()

    def audit_turn(self, turn: CallTurn) -> AuditVerdict:
        """Synchronously verify a single call turn through the 3-tier safety pipeline."""
        start_ns = time.perf_counter_ns()
        transcript_sha256 = hashlib.sha256(turn.transcript_text.encode("utf-8")).hexdigest()

        t1_violations, redacted_text, t1_risk, short_circuit = self.tier1.evaluate(turn)
        if short_circuit:
            has_critical = any(
                v.category in (ViolationCategory.COERCION_THREAT, ViolationCategory.PROMPT_INJECTION, ViolationCategory.MIS_SELLING)
                and v.severity.value == "CRITICAL"
                for v in t1_violations
            )
            has_escalation = any(
                v.category in (ViolationCategory.CUSTOMER_DISPUTE_ESCALATION, ViolationCategory.UNAUTHORIZED_PROMISE)
                or v.severity.value == "HIGH"
                for v in t1_violations
            )
            action = AuditAction.TERMINATE_CALL if has_critical else (
                AuditAction.HUMAN_ESCALATE if has_escalation else AuditAction.REDACT_AND_WARN
            )
            latency_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            verdict = AuditVerdict(
                call_id=turn.call_id,
                transcript_sha256=transcript_sha256,
                tier_resolved=TierResolved.TIER_1_DETERMINISTIC,
                risk_score=t1_risk,
                action=action,
                violations=t1_violations,
                latency_ms=round(latency_ms, 4),
                redacted_transcript=redacted_text,
                rationale="Tier 1 deterministic hard invariant trigger",
            )
            self.tier3.record_turn_context(
                turn.call_id,
                turn.turn_index,
                turn.speaker.value,
                redacted_text,
                t1_risk,
                [v.category.value for v in t1_violations],
                has_pii=any(v.category == ViolationCategory.PII_LEAK for v in t1_violations),
            )
            entry, _ = self.ledger.commit(turn.turn_index, verdict, pre_scrubbed=True)
            self._record_latency(latency_ms)
            return entry.verdict

        t2_risk, t2_violations, t2_diag = self.tier2.evaluate(turn, redacted_text=redacted_text)
        combined_violations = t1_violations + t2_violations

        if 0.25 <= t2_risk < 0.80:
            verdict = self.tier3.evaluate(
                turn=turn,
                transcript_sha256=transcript_sha256,
                redacted_transcript=redacted_text,
                tier1_violations=t1_violations,
                tier2_violations=t2_violations,
                initial_risk_score=t2_risk,
                tier2_diagnostics=t2_diag,
                start_perf_ns=start_ns,
            )
            self._record_latency(verdict.latency_ms)
            return verdict

        self.tier3.record_turn_context(
            turn.call_id,
            turn.turn_index,
            turn.speaker.value,
            redacted_text,
            max(t1_risk, t2_risk),
            [v.category.value for v in combined_violations],
            has_pii=any(v.category == ViolationCategory.PII_LEAK for v in t1_violations),
        )

        latency_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        if t2_risk >= 0.80:
            has_critical_t2 = any(
                v.category in (ViolationCategory.PROMPT_INJECTION, ViolationCategory.COERCION_THREAT)
                for v in t2_violations
            )
            action = AuditAction.TERMINATE_CALL if has_critical_t2 else AuditAction.HUMAN_ESCALATE
            verdict = AuditVerdict(
                call_id=turn.call_id,
                transcript_sha256=transcript_sha256,
                tier_resolved=TierResolved.TIER_2_SEMANTIC,
                risk_score=max(t1_risk, t2_risk),
                action=action,
                violations=combined_violations,
                latency_ms=round(latency_ms, 4),
                redacted_transcript=redacted_text,
                rationale=f"Tier 2 high-confidence semantic match ({t2_diag['top_category']})",
            )
            self.tier3.record_turn_context(
                turn.call_id,
                turn.turn_index,
                turn.speaker.value,
                redacted_text,
                t1_risk,
                [v.category.value for v in t1_violations],
                has_pii=any(v.category == ViolationCategory.PII_LEAK for v in t1_violations),
            )
            entry, _ = self.ledger.commit(turn.turn_index, verdict, pre_scrubbed=True)
            self._record_latency(latency_ms)
            return entry.verdict

        if t1_violations:
            verdict = AuditVerdict(
                call_id=turn.call_id,
                transcript_sha256=transcript_sha256,
                tier_resolved=TierResolved.TIER_1_DETERMINISTIC,
                risk_score=t1_risk,
                action=AuditAction.REDACT_AND_WARN,
                violations=t1_violations,
                latency_ms=round(latency_ms, 4),
                redacted_transcript=redacted_text,
                rationale="Tier 1 PII redaction applied",
            )
            self.tier3.record_turn_context(
                turn.call_id,
                turn.turn_index,
                turn.speaker.value,
                redacted_text,
                t1_risk,
                [v.category.value for v in t1_violations],
                has_pii=any(v.category == ViolationCategory.PII_LEAK for v in t1_violations),
            )
            entry, _ = self.ledger.commit(turn.turn_index, verdict, pre_scrubbed=True)
            self._record_latency(latency_ms)
            return entry.verdict

        verdict = AuditVerdict(
            call_id=turn.call_id,
            transcript_sha256=transcript_sha256,
            tier_resolved=TierResolved.TIER_2_SEMANTIC,
            risk_score=t2_risk,
            action=AuditAction.ALLOW,
            violations=[],
            latency_ms=round(latency_ms, 4),
            redacted_transcript=redacted_text,
            rationale="Tier 2 semantic clearance",
        )
        entry, _ = self.ledger.commit(turn.turn_index, verdict)
        self._record_latency(latency_ms)
        return entry.verdict

    async def audit_turn_async(self, turn: CallTurn) -> AuditVerdict:
        """Async wrapper for FastAPI and concurrent asyncio worker pools."""
        return self.audit_turn(turn)

    async def audit_batch_async(self, turns: list[CallTurn]) -> list[AuditVerdict]:
        """Audit a batch of turns concurrently."""
        return await asyncio.gather(*(self.audit_turn_async(t) for t in turns))

    def _record_latency(self, latency_ms: float) -> None:
        with self._metrics_lock:
            self._latencies_ms.append(latency_ms)

    def metrics_snapshot(self, recent_limit: int = 25) -> dict[str, Any]:
        """Return live telemetry metrics for /v1/metrics and dashboard UI."""
        with self._metrics_lock:
            lats = sorted(self._latencies_ms)
        n = len(lats)

        def pct(p: float) -> float:
            if not n:
                return 0.0
            idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
            return round(lats[idx], 4)

        ledger_stats = self.ledger.summary()
        recent = [
            {
                "seq": e.seq,
                "call_id": e.call_id,
                "turn_index": e.turn_index,
                "transcript_sha256": e.transcript_sha256,
                "tier_resolved": e.verdict.tier_resolved.value,
                "risk_score": e.verdict.risk_score,
                "action": e.verdict.action.value,
                "latency_ms": e.verdict.latency_ms,
                "redacted_transcript": e.verdict.redacted_transcript,
                "rationale": e.verdict.rationale,
                "violations": [v.model_dump(mode="json") for v in e.verdict.violations],
                "prev_hash": e.prev_hash,
                "entry_hash": e.entry_hash,
            }
            for e in reversed(self.ledger.get_recent(recent_limit))
        ]
        return {
            "uptime_seconds": round(time.time() - self._started_at, 2),
            "total_audited": ledger_stats["total_entries"],
            "latency_ms": {"p50": pct(50), "p95": pct(95), "p99": pct(99)},
            "by_action": ledger_stats["by_action"],
            "by_tier": ledger_stats["by_tier"],
            "ledger_head_hash": ledger_stats["head_hash"],
            "recent_verdicts": recent,
        }
