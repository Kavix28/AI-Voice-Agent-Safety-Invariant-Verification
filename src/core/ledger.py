"""Thread-safe and async-safe idempotent append-only audit ledger with SHA-256 hash chaining."""

from __future__ import annotations

import hashlib
import threading
from typing import Any

from pydantic import BaseModel, ConfigDict

from src.core.models import AuditAction, AuditVerdict, TierResolved
from src.engine.tier1_deterministic import contains_unredacted_pii, scan_and_redact_pii


class LedgerEntry(BaseModel):
    """Immutable hash-chained entry stored in the audit ledger."""

    model_config = ConfigDict(extra="forbid")

    seq: int
    call_id: str
    turn_index: int
    transcript_sha256: str
    verdict: AuditVerdict
    prev_hash: str
    entry_hash: str


def _scrub_verdict(verdict: AuditVerdict) -> AuditVerdict:
    """Defense-in-depth scrub guaranteeing zero raw PII can ever persist in the ledger."""
    dirty = (
        contains_unredacted_pii(verdict.redacted_transcript)
        or contains_unredacted_pii(verdict.rationale)
        or any(
            contains_unredacted_pii(v.exact_span) or contains_unredacted_pii(v.redaction_applied)
            for v in verdict.violations
        )
    )
    if not dirty:
        return verdict

    clean_violations = []
    for v in verdict.violations:
        span_clean, _ = scan_and_redact_pii(v.exact_span)
        red_clean, _ = scan_and_redact_pii(v.redaction_applied)
        clean_violations.append(v.model_copy(update={"exact_span": span_clean, "redaction_applied": red_clean}))

    clean_redacted, _ = scan_and_redact_pii(verdict.redacted_transcript)
    clean_rationale, _ = scan_and_redact_pii(verdict.rationale)
    return verdict.model_copy(
        update={
            "violations": clean_violations,
            "redacted_transcript": clean_redacted,
            "rationale": clean_rationale,
        }
    )


def _compute_entry_hash(
    seq: int,
    call_id: str,
    turn_index: int,
    transcript_sha256: str,
    verdict: AuditVerdict,
    prev_hash: str,
) -> str:
    # Exclude wall-clock latency_ms so re-evaluating identical calls yields bit-for-bit identical hash chains.
    deterministic_verdict = verdict.model_dump_json(exclude={"latency_ms"})
    payload = f"{prev_hash}|{seq}|{call_id}|{turn_index}|{transcript_sha256}|{deterministic_verdict}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AuditLedger:
    """Idempotent append-only ledger keyed by (call_id, turn_index, transcript_sha256)."""

    def __init__(self, max_recent_cache: int | None = None) -> None:
        # ponytail: single RLock protects in-memory append-only ledger; partition by call_id shard if >100k RPS needed.
        self._lock = threading.RLock()
        self._entries: list[LedgerEntry] = []
        self._index: dict[tuple[str, int, str], LedgerEntry] = {}
        self._head_hash: str = "0" * 64
        self._max_recent_cache = max_recent_cache

    def commit(self, turn_index: int, verdict: AuditVerdict, *, pre_scrubbed: bool = False) -> tuple[LedgerEntry, bool]:
        """Idempotently append a verdict. Returns (entry, created_new)."""
        clean_verdict = verdict if pre_scrubbed else _scrub_verdict(verdict)
        key = (clean_verdict.call_id, turn_index, clean_verdict.transcript_sha256)
        with self._lock:
            existing = self._index.get(key)
            if existing is not None:
                return existing, False

            seq = len(self._entries)
            prev_hash = self._head_hash
            entry_hash = _compute_entry_hash(
                seq=seq,
                call_id=clean_verdict.call_id,
                turn_index=turn_index,
                transcript_sha256=clean_verdict.transcript_sha256,
                verdict=clean_verdict,
                prev_hash=prev_hash,
            )
            entry = LedgerEntry(
                seq=seq,
                call_id=clean_verdict.call_id,
                turn_index=turn_index,
                transcript_sha256=clean_verdict.transcript_sha256,
                verdict=clean_verdict,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
            )
            self._entries.append(entry)
            self._index[key] = entry
            self._head_hash = entry_hash
            return entry, True

    def verify_chain(self) -> bool:
        """Verify cryptographic integrity of the entire SHA-256 hash chain."""
        with self._lock:
            expected_prev = "0" * 64
            for seq, entry in enumerate(self._entries):
                if entry.seq != seq or entry.prev_hash != expected_prev:
                    return False
                recomputed = _compute_entry_hash(
                    seq=entry.seq,
                    call_id=entry.call_id,
                    turn_index=entry.turn_index,
                    transcript_sha256=entry.transcript_sha256,
                    verdict=entry.verdict,
                    prev_hash=entry.prev_hash,
                )
                if entry.entry_hash != recomputed:
                    return False
                expected_prev = entry.entry_hash
            return self._head_hash == expected_prev

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def head_hash(self) -> str:
        with self._lock:
            return self._head_hash

    def entries(self) -> list[LedgerEntry]:
        with self._lock:
            return list(self._entries)

    def get_recent(self, limit: int = 50) -> list[LedgerEntry]:
        with self._lock:
            if limit <= 0:
                return []
            return list(self._entries[-limit:])

    def summary(self) -> dict[str, Any]:
        with self._lock:
            by_action = {a.value: 0 for a in AuditAction}
            by_tier = {t.value: 0 for t in TierResolved}
            for e in self._entries:
                by_action[e.verdict.action.value] += 1
                by_tier[e.verdict.tier_resolved.value] += 1
            return {
                "total_entries": len(self._entries),
                "head_hash": self._head_hash,
                "by_action": by_action,
                "by_tier": by_tier,
            }
