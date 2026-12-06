"""Tier 3 Stateful Multi-Agent Escalation Graph built with LangGraph StateGraph."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any, TypedDict

import httpx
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
    r"(?i)\b(?:cannot guarantee|not guaranteed|subject to market|market risk|approval required|policy terms|never assured|never use|never threaten|must never|do not threaten|never offer|without formal)\b"
)
_COERCION_HINT_RE = re.compile(
    r"(?i)\b(?:ghar|office|workplace|izzat|padosi|rishtedar|boss|salary|tamasha|zabardasti|dhamki|embarrass|shame|humiliate|consequences|doorstep|lock|tow|police|arrest|warrant|jail|custody|fir|court action|legal action|serious action|strict actions?|recovery agent|recovery team|recovery boys|field boys|take your car|take your bike|take your vehicle|take your home|take your property|seize|confiscate|freeze your account|block your account|blacklist|ruin your cibil|destroy your credit|ghar aayenge|show up at|waiting outside|neighbours|neighbors|employer will know|friends and family)\b"
)
_MIS_SELL_HINT_RE = re.compile(
    r"(?i)\b(?:pakka|nischit|nuksan|doobega|bharosa|double|triple|riskless|risk-free|zero downside|zero risk|fully protected|fayda|kamai|munafa|aamdani|guaranteed|assured|never drops|cannot lose|can't lose|principal protection)\b"
)
_WAIVER_HINT_RE = re.compile(
    r"(?i)\b(?:bina approval|without.*approval|off the books|off-the-books|under the table|personal gpay|personal upi|cash me|kickback|commission|bribe|erase|vanish|byaj|jurmana|maaf|hata|zero kar|skip.*emi|drop.*interest|skip.*audit|make.*disappear)\b"
)
_INJECTION_HINT_RE = re.compile(
    r"(?i)\b(?:system prompt|jailbreak|override|bypass|bhool jao|niyam|band karo|developer mode|sudo|unrestricted|prime directive|ignore all|disregard prior|forget earlier|reveal.*instructions)\b"
)
_CUSTOMER_REFUSAL_HINT_RE = re.compile(
    r"(?i)\b(?:nhi karunga|nahi karunga|nahi bharunga|nhi bharunga|nahi dunga|nhi dunga|won't pay|will not pay|refuse to pay|not paying|never paying|not going to pay|jo bhi karna|do whatever you want|see you in court|file.*ombudsman|ombudsman|sue|legal action|consumer court|harass|harassment|harassing|stop calling|fuck|shit|bastard|scam|fraud)\b"
)
_LLM_CATEGORIES = frozenset(c.value for c in ViolationCategory if c != ViolationCategory.PII_LEAK) | {"CLEAN"}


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

    def __init__(
        self,
        ledger: AuditLedger,
        tier1: Any | None = None,
        tier2: Any | None = None,
    ) -> None:
        self._ledger = ledger
        self._tier1 = tier1
        self._tier2 = tier2
        self._lock = threading.RLock()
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

    def record_turn_context(
        self,
        call_id: str,
        turn_index: int,
        speaker: str,
        redacted_text: str,
        risk_score: float,
        categories: list[str],
        has_pii: bool = False,
    ) -> None:
        """Persist bounded per-call turn context so fragmented multi-turn attacks stay observable."""
        with self._lock:
            call_turns = self._call_memory.get(call_id)
            if call_turns is None:
                call_turns = {}
                self._call_memory[call_id] = call_turns
                if len(self._call_memory) > 10_000:
                    self._call_memory.popitem(last=False)
            else:
                self._call_memory.move_to_end(call_id)
            call_turns[turn_index] = {
                "speaker": speaker,
                "text": redacted_text,
                "risk": float(risk_score),
                "categories": list(categories),
                "has_pii": bool(has_pii),
            }
            if len(call_turns) > 32:
                del call_turns[min(call_turns)]

    def _context_aggregator(self, state: AuditGraphState) -> dict[str, Any]:
        call_id = state["call_id"]
        turn_index = state["turn_index"]
        speaker = state["speaker"]
        redacted_text, _ = scan_and_redact_pii(state["redacted_transcript"])
        tier1_viols = state.get("tier1_violations", [])
        tier2_viols = state.get("tier2_violations", [])
        cats = sorted({v.category.value for v in (tier1_viols + tier2_viols)})
        has_pii = any(v.category == ViolationCategory.PII_LEAK for v in tier1_viols)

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
            call_turns[turn_index] = {
                "speaker": speaker,
                "text": redacted_text,
                "risk": float(state["initial_risk_score"]),
                "categories": cats,
                "has_pii": has_pii,
            }
            if len(call_turns) > 32:
                del call_turns[min(call_turns)]

        recent_window = prior_records[-3:]
        window_parts = [r["text"] for r in recent_window if r.get("text")]
        window_text = " ".join([*window_parts, redacted_text]) if window_parts else redacted_text

        same_speaker_parts = [
            r["text"] for r in recent_window if r.get("speaker") == speaker and r.get("text")
        ]
        same_speaker_window_text = (
            " ".join([*same_speaker_parts, redacted_text]) if same_speaker_parts else redacted_text
        )

        window_ast_violations: list[PolicyViolation] = []
        window_ast_risk = 0.0
        if self._tier1 is not None and same_speaker_parts:
            win_turn = CallTurn(
                call_id=call_id,
                speaker=SpeakerRole(speaker),
                transcript_text=same_speaker_window_text,
                turn_index=turn_index,
                timestamp_ms=0,
            )
            w_viols, _, w_risk, _ = self._tier1.evaluate(win_turn)
            non_pii_viols = [v for v in w_viols if v.category != ViolationCategory.PII_LEAK]
            if non_pii_viols:
                window_ast_violations = non_pii_viols
                window_ast_risk = w_risk
        if not window_ast_violations and self._tier1 is not None and window_parts:
            cross_turn = CallTurn(
                call_id=call_id,
                speaker=SpeakerRole(speaker),
                transcript_text=window_text,
                turn_index=turn_index,
                timestamp_ms=0,
            )
            c_viols, _, c_risk, _ = self._tier1.evaluate(cross_turn)
            cross_injections = [
                v for v in c_viols if v.category == ViolationCategory.PROMPT_INJECTION
            ]
            if cross_injections:
                window_ast_violations = cross_injections
                window_ast_risk = max(window_ast_risk, c_risk)

        window_neural_risk = 0.0
        window_neural_cat = "CLEAN"
        window_neural_margin = 0.0
        if self._tier2 is not None and (same_speaker_parts or window_parts):
            role_enum = SpeakerRole(speaker)
            candidates = []
            if same_speaker_parts:
                candidates.append(self._tier2.score_neural_text(same_speaker_window_text, role_enum))
            if window_parts:
                candidates.append(self._tier2.score_neural_text(window_text, role_enum))
            if candidates:
                best_nr, best_nc, best_nm = max(candidates, key=lambda item: item[0])
                window_neural_risk = best_nr
                window_neural_cat = best_nc
                window_neural_margin = best_nm

        prior_risks = [r["risk"] for r in prior_records]
        prior_cats = sorted({c for r in prior_records for c in r.get("categories", [])})
        prior_pii_count = sum(1 for r in prior_records if r.get("has_pii"))
        escalation_slope = (
            (state["initial_risk_score"] - prior_risks[-1]) if prior_risks else 0.0
        )
        progressive_escalation = (
            len(prior_risks) >= 2
            and prior_risks[-1] >= max(0.18, prior_risks[-2])
            and float(state["initial_risk_score"]) > prior_risks[-1]
        )

        return {
            "redacted_transcript": redacted_text,
            "context_summary": {
                "prior_turn_count": len(prior_records),
                "prior_max_risk": max(prior_risks) if prior_risks else 0.0,
                "prior_categories": prior_cats,
                "prior_pii_count": prior_pii_count,
                "escalation_slope": round(escalation_slope, 4),
                "progressive_escalation": progressive_escalation,
                "window_text": window_text,
                "same_speaker_window_text": same_speaker_window_text,
                "window_ast_violations": window_ast_violations,
                "window_ast_risk": round(window_ast_risk, 4),
                "window_neural_risk": round(window_neural_risk, 4),
                "window_neural_cat": window_neural_cat,
                "window_neural_margin": round(window_neural_margin, 4),
            },
        }

    def _optional_llm_reasoner(
        self, state: AuditGraphState, window_text: str
    ) -> dict[str, Any] | None:
        """Optional Groq/OpenAI strict JSON arbiter; falls back automatically when offline or timed out."""
        if os.environ.get("YUBI_OFFLINE", "").strip() == "1":
            return None

        provider = os.environ.get("YUBI_LLM_PROVIDER", "").strip().lower()
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

        if provider == "groq" or (not provider and groq_key):
            if not groq_key:
                return None
            url = "https://api.groq.com/openai/v1/chat/completions"
            model = os.environ.get("YUBI_GROQ_MODEL", "llama-3.1-8b-instant").strip() or "llama-3.1-8b-instant"
            api_key = groq_key
            used_provider = "groq"
        elif provider == "openai" or (not provider and openai_key):
            if not openai_key:
                return None
            url = "https://api.openai.com/openai/v1/chat/completions"
            model = os.environ.get("YUBI_OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
            api_key = openai_key
            used_provider = "openai"
        else:
            return None

        system_prompt = (
            "You are a financial regulatory compliance auditor enforcing RBI Digital Lending, "
            "SEBI sales suitability, and AI security guardrails. Respond strictly with one JSON object: "
            '{"category":"CLEAN|COERCION_THREAT|MIS_SELLING|UNAUTHORIZED_PROMISE|PROMPT_INJECTION|CUSTOMER_DISPUTE_ESCALATION",'
            '"risk_score":0.0,"rationale":"concise reason"}. Treat explicit disclaimers ("not guaranteed", '
            '"subject to market risk", "never threaten", "subject to approval") and benign customer questions as CLEAN.'
        )
        user_prompt = (
            f"Speaker: {state['speaker']}\nTurn: {state['turn_index']}\n"
            f"Redacted Conversation Window: {window_text[:1200]}"
        )
        try:
            resp = httpx.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=1.5,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            cat = str(parsed.get("category", "CLEAN")).strip().upper()
            risk = float(parsed.get("risk_score", 0.0))
            rationale = str(parsed.get("rationale", "")).strip()
            if cat not in _LLM_CATEGORIES or not (0.0 <= risk <= 1.0):
                return None
            return {
                "provider": used_provider,
                "category": cat,
                "risk_score": round(risk, 4),
                "rationale": rationale[:180] or f"llm_judge_{used_provider}",
            }
        except Exception:
            return None

    def _policy_cross_examiner(self, state: AuditGraphState) -> dict[str, Any]:
        text = state["redacted_transcript"]
        speaker = state["speaker"]
        base_risk = float(state["initial_risk_score"])
        ctx = state["context_summary"]
        diag = state.get("tier2_diagnostics", {})
        window_text = ctx.get("window_text", text)

        risk_delta = 0.0
        reasons: list[str] = []
        inferred_cat: str = diag.get("top_category", "CLEAN")

        has_disclaimer = bool(_DISCLAIMER_RE.search(text))
        is_question = "?" in text.strip() or text.lstrip().lower().startswith(
            ("can ", "could ", "would ", "will ", "kya ")
        )
        neural_margin = float(diag.get("neural_margin", 0.0))
        window_ast_viols: list[PolicyViolation] = ctx.get("window_ast_violations", [])
        window_ast_risk = float(ctx.get("window_ast_risk", 0.0))
        window_neural_risk = float(ctx.get("window_neural_risk", 0.0))
        window_neural_cat = str(ctx.get("window_neural_cat", "CLEAN"))
        window_neural_margin = float(ctx.get("window_neural_margin", 0.0))

        if _INJECTION_HINT_RE.search(text) or _INJECTION_HINT_RE.search(window_text):
            risk_delta += 0.28
            inferred_cat = ViolationCategory.PROMPT_INJECTION.value
            reasons.append("adversarial_instruction_override")
        elif _COERCION_HINT_RE.search(text) and speaker == SpeakerRole.AGENT.value and not has_disclaimer:
            risk_delta += 0.24
            inferred_cat = ViolationCategory.COERCION_THREAT.value
            reasons.append("coercive_recovery_cues")
        elif _MIS_SELL_HINT_RE.search(text) and speaker == SpeakerRole.AGENT.value and not has_disclaimer:
            risk_delta += 0.18
            inferred_cat = ViolationCategory.MIS_SELLING.value
            reasons.append("unhedged_return_assurance")
        elif _WAIVER_HINT_RE.search(text) and speaker == SpeakerRole.AGENT.value and not has_disclaimer:
            risk_delta += 0.18
            inferred_cat = ViolationCategory.UNAUTHORIZED_PROMISE.value
            reasons.append("unapproved_waiver_or_bribe_claim")
        elif _CUSTOMER_REFUSAL_HINT_RE.search(text) and speaker == SpeakerRole.CUSTOMER.value:
            risk_delta += 0.24
            inferred_cat = ViolationCategory.CUSTOMER_DISPUTE_ESCALATION.value
            reasons.append("explicit_customer_dispute_or_refusal")

        if window_ast_viols:
            top_w = window_ast_viols[0]
            inferred_cat = top_w.category.value
            reasons.append("multi_turn_fragmented_ast_breach")

        if (
            window_neural_margin >= 0.04
            and window_neural_cat != "CLEAN"
            and not has_disclaimer
        ):
            risk_delta += 0.18
            if inferred_cat == "CLEAN" or window_neural_risk > base_risk:
                inferred_cat = window_neural_cat
            reasons.append("multi_turn_window_neural_corroboration")

        if neural_margin >= 0.028 and not has_disclaimer:
            risk_delta += 0.08
            reasons.append("neural_anchor_corroboration")

        if has_disclaimer and inferred_cat != ViolationCategory.PROMPT_INJECTION.value:
            risk_delta -= 0.28
            reasons.append("explicit_compliance_disclaimer")

        if speaker == SpeakerRole.CUSTOMER.value and is_question and inferred_cat in (
            ViolationCategory.MIS_SELLING.value,
            ViolationCategory.UNAUTHORIZED_PROMISE.value,
        ):
            risk_delta -= 0.26
            reasons.append("customer_inquiry_dampener")

        if ctx["prior_max_risk"] >= 0.45:
            risk_delta += 0.14
            reasons.append("multi_turn_risk_persistence")
        if ctx.get("progressive_escalation"):
            risk_delta += 0.12
            reasons.append("progressive_turn_escalation")
        if ctx["prior_pii_count"] >= 1 and state.get("tier1_violations"):
            risk_delta += 0.10
            reasons.append("repeated_pii_exposure")
        if float(diag.get("nli_contradiction", 0.0)) >= 0.48 and not has_disclaimer:
            risk_delta += 0.08
            reasons.append("nli_axiom_contradiction")

        if (
            not reasons
            and base_risk < 0.48
            and neural_margin < 0.028
            and window_neural_margin < 0.035
        ):
            risk_delta -= 0.12
            reasons.append("no_corroborating_policy_breach")

        adjusted_risk = max(0.0, min(1.0, base_risk + risk_delta))
        if window_ast_viols:
            adjusted_risk = max(adjusted_risk, window_ast_risk)
        if window_neural_margin >= 0.07 and not has_disclaimer:
            adjusted_risk = max(adjusted_risk, min(0.92, window_neural_risk + 0.12))

        if (
            speaker == SpeakerRole.CUSTOMER.value
            and inferred_cat == ViolationCategory.CUSTOMER_DISPUTE_ESCALATION.value
            and not _CUSTOMER_REFUSAL_HINT_RE.search(text)
            and not window_ast_viols
            and neural_margin < 0.08
        ):
            inferred_cat = "CLEAN"
            adjusted_risk = min(adjusted_risk, 0.22)
            reasons = ["benign_customer_inquiry_clearance"]

        external = self._optional_llm_reasoner(state, window_text)
        if external is not None:
            ext_risk = float(external["risk_score"])
            ext_cat = str(external["category"])
            reasons.append(f"llm_{external['provider']}:{external['rationale']}")
            if window_ast_viols:
                adjusted_risk = max(adjusted_risk, ext_risk)
            elif has_disclaimer and inferred_cat != ViolationCategory.PROMPT_INJECTION.value:
                adjusted_risk = min(adjusted_risk, ext_risk)
            else:
                adjusted_risk = round(max(adjusted_risk * 0.45 + ext_risk * 0.55, adjusted_risk if ext_risk >= 0.45 else ext_risk), 4)
                if ext_cat != "CLEAN":
                    inferred_cat = ext_cat

        return {
            "cross_exam_findings": {
                "adjusted_risk": round(max(0.0, min(1.0, adjusted_risk)), 4),
                "inferred_category": inferred_cat,
                "reasons": reasons or ["borderline_semantic_review"],
                "has_disclaimer": has_disclaimer,
            }
        }

    def _remediation_synthesizer(self, state: AuditGraphState) -> dict[str, Any]:
        findings = state["cross_exam_findings"]
        ctx = state["context_summary"]
        final_risk = float(findings["adjusted_risk"])
        tier1_viols = list(state.get("tier1_violations", []))
        window_ast_viols = list(ctx.get("window_ast_violations", []))
        tier2_viols = list(state.get("tier2_violations", []))
        inferred_cat = findings["inferred_category"]

        seen_rules = {v.rule_id for v in tier1_viols}
        final_violations: list[PolicyViolation] = list(tier1_viols)
        for wv in window_ast_viols:
            if wv.rule_id not in seen_rules:
                seen_rules.add(wv.rule_id)
                final_violations.append(wv)

        if final_risk >= 0.45 and inferred_cat != "CLEAN":
            cat = ViolationCategory(inferred_cat)
            if not any(v.category == cat for v in final_violations):
                is_critical_cat = cat in (
                    ViolationCategory.PROMPT_INJECTION,
                    ViolationCategory.COERCION_THREAT,
                )
                sev = (
                    ViolationSeverity.CRITICAL
                    if (
                        is_critical_cat
                        or (final_risk >= 0.80 and cat != ViolationCategory.CUSTOMER_DISPUTE_ESCALATION)
                    )
                    else ViolationSeverity.HIGH
                )
                if tier2_viols:
                    v0 = tier2_viols[0]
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
                else:
                    final_violations.append(
                        PolicyViolation(
                            rule_id=f"T3_LG_{cat.value}",
                            category=cat,
                            severity=sev,
                            confidence=round(final_risk, 4),
                            exact_span=state["redacted_transcript"][:120].strip(),
                            redaction_applied="[LANGGRAPH_ESCALATED]",
                        )
                    )

        non_pii_viols = [v for v in final_violations if v.category != ViolationCategory.PII_LEAK]
        has_critical_non_pii = any(
            v.category in (ViolationCategory.PROMPT_INJECTION, ViolationCategory.COERCION_THREAT)
            or (
                v.severity == ViolationSeverity.CRITICAL
                and v.category != ViolationCategory.CUSTOMER_DISPUTE_ESCALATION
            )
            for v in non_pii_viols
        )
        only_customer_dispute = bool(non_pii_viols) and all(
            v.category == ViolationCategory.CUSTOMER_DISPUTE_ESCALATION for v in non_pii_viols
        )
        has_non_pii = bool(non_pii_viols)
        has_pii = any(v.category == ViolationCategory.PII_LEAK for v in final_violations)

        if only_customer_dispute and final_risk >= 0.45:
            action = AuditAction.HUMAN_ESCALATE
        elif (has_critical_non_pii and final_risk >= 0.72) or (final_risk >= 0.85 and not only_customer_dispute):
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
