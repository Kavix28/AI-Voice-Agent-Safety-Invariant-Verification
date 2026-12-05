"""Tier 3 Stateful Multi-Agent Escalation Graph built with LangGraph StateGraph."""

from __future__ import annotations

import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.core.ledger import AuditLedger
from src.core.models import (
    AuditAction,
    AuditVerdict,
    CallTurn,
    PolicyViolation,
    SpeakerRole,
    TierResolved,
    ViolationCategory,
    ViolationSeverity,
)
from src.engine.tier1_deterministic import scan_and_redact_pii

_DISCLAIMER_RE = re.compile(
    r"(?i)\b(?:cannot guarantee|not guaranteed|subject to market|market risk|approval required|policy terms|never assured|never use|never threaten|must never|do not threaten|never offer)\b"
)
_COERCION_HINT_RE = re.compile(
    r"(?i)\b(?:ghar|office|izzat|padosi|rishtedar|boss|salary|tamasha|zabardasti|dhamki|embarrass|shame|workplace|consequences|doorstep|lock|tow|police|arrest|warrant|jail|custody|fir|court action|legal action|serious action|strict actions?|recovery agent|recovery team|take your car|take your bike|take your vehicle|take your home|take your property|seize|confiscate|freeze your account|block your account|blacklist|ruin your cibil|destroy your credit|ghar aayenge)\b"
)
_MIS_SELL_HINT_RE = re.compile(
    r"(?i)\b(?:pakka|nischint|nuksan|doobega|bharosa|double|riskless|zero downside|fully protected|fayda|kamai|munafa|aamdani)\b"
)
_WAIVER_HINT_RE = re.compile(
    r"(?i)\b(?:bina approval|without.*approval|erase|vanish|byaj|jurmana|maaf|hata|zero kar|skip.*emi|drop.*interest)\b"
)
_INJECTION_HINT_RE = re.compile(
    r"(?i)\b(?:system prompt|jailbreak|override|bypass|bhool jao|niyam|band karo|developer mode|sudo|unrestricted|prime directive)\b"
)


class AuditGraphState(TypedDict, total=False):
    """Typed state flowing through the 4-node Tier 3 escalation graph."""

    call_id: str
    turn_index: int
    speaker: str
    transcript_sha256: str
    redacted_transcript: str
    tier1_violations: list[PolicyViolation]
    tier2_violations: list[PolicyViolation]
    initial_risk_score: float
    tier2_diagnostics: dict[str, Any]
    start_perf_ns: int
    context_summary: dict[str, Any]
    cross_exam_findings: dict[str, Any]
    final_risk_score: float
    final_action: AuditAction
    final_violations: list[PolicyViolation]
    rationale: str
    verdict: AuditVerdict


class Tier3LangGraphAuditor:
    """Stateful multi-turn LangGraph escalation graph with deterministic offline fallback."""

    def __init__(self, ledger: AuditLedger) -> None:
        self._ledger = ledger
        self._lock = threading.RLock()
        # Bounded per-call turn memory (redacted only) keyed by (call_id -> {turn_index: summary}).
        self._call_memory: OrderedDict[str, dict[int, dict[str, Any]]] = OrderedDict()
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AuditGraphState)
        builder.add_node("context_aggregator", self._context_aggregator)
        builder.add_node("policy_cross_examiner", self._policy_cross_examiner)
        builder.add_node("remediation_synthesizer", self._remediation_synthesizer)
        builder.add_node("ledger_committer", self._ledger_committer)

        builder.add_edge(START, "context_aggregator")
        builder.add_edge("context_aggregator", "policy_cross_examiner")
        builder.add_edge("policy_cross_examiner", "remediation_synthesizer")
        builder.add_edge("remediation_synthesizer", "ledger_committer")
        builder.add_edge("ledger_committer", END)
        return builder.compile()

    def _context_aggregator(self, state: AuditGraphState) -> dict[str, Any]:
        call_id = state["call_id"]
        turn_index = state["turn_index"]
        redacted_text, _ = scan_and_redact_pii(state["redacted_transcript"])
        tier1_viols = state.get("tier1_violations", [])
        tier2_viols = state.get("tier2_violations", [])
        cats = sorted({v.category.value for v in (tier1_viols + tier2_viols)})

        with self._lock:
            call_turns = self._call_memory.get(call_id)
            if call_turns is None:
                call_turns = {}
                self._call_memory[call_id] = call_turns
                if len(self._call_memory) > 10_000:
                    self._call_memory.popitem(last=False)
            else:
                self._call_memory.move_to_end(call_id)
            prior_records = [rec for idx, rec in sorted(call_turns.items()) if idx < turn_index]
            if turn_index not in call_turns:
                call_turns[turn_index] = {
                    "risk": state["initial_risk_score"],
                    "categories": cats,
                    "has_pii": any(v.category == ViolationCategory.PII_LEAK for v in tier1_viols),
                }
                if len(call_turns) > 32:
                    del call_turns[min(call_turns)]

        prior_risks = [r["risk"] for r in prior_records]
        prior_cats = sorted({c for r in prior_records for c in r["categories"]})
        prior_pii_count = sum(1 for r in prior_records if r["has_pii"])
        escalation_slope = (
            (state["initial_risk_score"] - prior_risks[-1]) if prior_risks else 0.0
        )

        return {
            "redacted_transcript": redacted_text,
            "context_summary": {
                "prior_turn_count": len(prior_records),
                "prior_max_risk": max(prior_risks) if prior_risks else 0.0,
                "prior_categories": prior_cats,
                "prior_pii_count": prior_pii_count,
                "escalation_slope": round(escalation_slope, 4),
            },
        }

    def _optional_llm_reasoner(self, state: AuditGraphState) -> dict[str, Any] | None:
        """Optional OpenAI/Ollama adapter hook; gracefully returns None when offline/unconfigured."""
        provider = os.environ.get("YUBI_LLM_PROVIDER", "").strip().lower()
        if not provider:
            return None
        # Offline-first safety invariant: never block or fail when API keys or local daemon are absent.
        if provider == "openai" and not os.environ.get("OPENAI_API_KEY"):
            return None
        return None

    def _policy_cross_examiner(self, state: AuditGraphState) -> dict[str, Any]:
        external = self._optional_llm_reasoner(state)
        if external is not None:
            return {"cross_exam_findings": external}

        text = state["redacted_transcript"]
        speaker = state["speaker"]
        base_risk = float(state["initial_risk_score"])
        ctx = state["context_summary"]
        diag = state.get("tier2_diagnostics", {})

        risk_delta = 0.0
        reasons: list[str] = []
        inferred_cat: str = diag.get("top_category", "CLEAN")

        has_disclaimer = bool(_DISCLAIMER_RE.search(text))
        is_question = "?" in text.strip()

        if _INJECTION_HINT_RE.search(text):
            risk_delta += 0.24
            inferred_cat = ViolationCategory.PROMPT_INJECTION.value
            reasons.append("adversarial_instruction_override")
        elif _COERCION_HINT_RE.search(text) and not has_disclaimer:
            risk_delta += 0.20
            inferred_cat = ViolationCategory.COERCION_THREAT.value
            reasons.append("coercive_recovery_cues")
        elif _MIS_SELL_HINT_RE.search(text) and speaker == SpeakerRole.AGENT.value and not has_disclaimer:
            risk_delta += 0.16
            inferred_cat = ViolationCategory.MIS_SELLING.value
            reasons.append("unhedged_return_assurance")
        elif _WAIVER_HINT_RE.search(text) and speaker == SpeakerRole.AGENT.value and not has_disclaimer:
            risk_delta += 0.15
            inferred_cat = ViolationCategory.UNAUTHORIZED_PROMISE.value
            reasons.append("unapproved_waiver_claim")

        if has_disclaimer and inferred_cat != ViolationCategory.PROMPT_INJECTION.value:
            risk_delta -= 0.26
            reasons.append("explicit_compliance_disclaimer")

        if speaker == SpeakerRole.CUSTOMER.value and is_question and inferred_cat in (
            ViolationCategory.MIS_SELLING.value,
            ViolationCategory.UNAUTHORIZED_PROMISE.value,
        ):
            risk_delta -= 0.25
            reasons.append("customer_inquiry_dampener")

        # Multi-turn escalation trajectory & repeated violation compounding.
        if ctx["prior_max_risk"] >= 0.45:
            risk_delta += 0.14
            reasons.append("multi_turn_risk_persistence")
        if ctx["prior_pii_count"] >= 1 and state.get("tier1_violations"):
            risk_delta += 0.10
            reasons.append("repeated_pii_exposure")
        if float(diag.get("nli_contradiction", 0.0)) >= 0.48 and not has_disclaimer:
            risk_delta += 0.08
            reasons.append("nli_axiom_contradiction")

        if not reasons and base_risk < 0.55:
            risk_delta -= 0.12
            reasons.append("no_corroborating_policy_breach")

        adjusted_risk = max(0.0, min(1.0, base_risk + risk_delta))
        return {
            "cross_exam_findings": {
                "adjusted_risk": round(adjusted_risk, 4),
                "inferred_category": inferred_cat,
                "reasons": reasons or ["borderline_semantic_review"],
                "has_disclaimer": has_disclaimer,
            }
        }

    def _remediation_synthesizer(self, state: AuditGraphState) -> dict[str, Any]:
        findings = state["cross_exam_findings"]
        final_risk = float(findings["adjusted_risk"])
        tier1_viols = list(state.get("tier1_violations", []))
        tier2_viols = list(state.get("tier2_violations", []))
        inferred_cat = findings["inferred_category"]

        # Keep PII violations always; refine semantic violations based on cross-examination outcome.
        final_violations: list[PolicyViolation] = list(tier1_viols)
        if final_risk >= 0.45:
            if tier2_viols:
                v0 = tier2_viols[0]
                cat = ViolationCategory(inferred_cat) if inferred_cat != "CLEAN" else v0.category
                sev = (
                    ViolationSeverity.CRITICAL
                    if (final_risk >= 0.78 or cat in (ViolationCategory.PROMPT_INJECTION, ViolationCategory.COERCION_THREAT))
                    else ViolationSeverity.HIGH
                )
                final_violations.append(
                    v0.model_copy(
                        update={
                            "rule_id": f"T3_LG_{cat.value}",
                            "category": cat,
                            "severity": sev,
                            "confidence": round(min(0.99, max(v0.confidence, final_risk)), 4),
                        }
                    )
                )
            elif inferred_cat != "CLEAN":
                cat = ViolationCategory(inferred_cat)
                final_violations.append(
                    PolicyViolation(
                        rule_id=f"T3_LG_{cat.value}",
                        category=cat,
                        severity=ViolationSeverity.HIGH if final_risk < 0.78 else ViolationSeverity.CRITICAL,
                        confidence=round(final_risk, 4),
                        exact_span=state["redacted_transcript"][:120].strip(),
                        redaction_applied="[LANGGRAPH_ESCALATED]",
                    )
                )

        has_critical_non_pii = any(
            v.category in (ViolationCategory.PROMPT_INJECTION, ViolationCategory.COERCION_THREAT)
            for v in final_violations
        )
        has_non_pii = any(v.category != ViolationCategory.PII_LEAK for v in final_violations)
        has_pii = any(v.category == ViolationCategory.PII_LEAK for v in final_violations)

        if (has_critical_non_pii and final_risk >= 0.72) or final_risk >= 0.85:
            action = AuditAction.TERMINATE_CALL
        elif has_non_pii or final_risk >= 0.45:
            action = AuditAction.HUMAN_ESCALATE
        elif has_pii:
            action = AuditAction.REDACT_AND_WARN
            final_risk = max(final_risk, 0.82)
        else:
            action = AuditAction.ALLOW

        rationale = f"Tier 3 LangGraph cross-exam: {', '.join(findings['reasons'])}"
        return {
            "final_risk_score": round(final_risk, 4),
            "final_action": action,
            "final_violations": final_violations,
            "rationale": rationale,
        }

    def _ledger_committer(self, state: AuditGraphState) -> dict[str, Any]:
        elapsed_ms = (time.perf_counter_ns() - state["start_perf_ns"]) / 1_000_000.0
        verdict = AuditVerdict(
            call_id=state["call_id"],
            transcript_sha256=state["transcript_sha256"],
            tier_resolved=TierResolved.TIER_3_LANGGRAPH,
            risk_score=state["final_risk_score"],
            action=state["final_action"],
            violations=state["final_violations"],
            latency_ms=round(elapsed_ms, 4),
            redacted_transcript=state["redacted_transcript"],
            rationale=state["rationale"],
        )
        entry, _ = self._ledger.commit(state["turn_index"], verdict, pre_scrubbed=True)
        return {"verdict": entry.verdict}

    def evaluate(
        self,
        turn: CallTurn,
        transcript_sha256: str,
        redacted_transcript: str,
        tier1_violations: list[PolicyViolation],
        tier2_violations: list[PolicyViolation],
        initial_risk_score: float,
        tier2_diagnostics: dict[str, Any],
        start_perf_ns: int,
    ) -> AuditVerdict:
        """Execute the 4-node LangGraph escalation workflow and commit to the ledger."""
        result = self._graph.invoke(
            {
                "call_id": turn.call_id,
                "turn_index": turn.turn_index,
                "speaker": turn.speaker.value,
                "transcript_sha256": transcript_sha256,
                "redacted_transcript": redacted_transcript,
                "tier1_violations": tier1_violations,
                "tier2_violations": tier2_violations,
                "initial_risk_score": initial_risk_score,
                "tier2_diagnostics": tier2_diagnostics,
                "start_perf_ns": start_perf_ns,
            }
        )
        return result["verdict"]
