"""FastAPI compliance audit service and live telemetry dashboard."""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import Body, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.asr import AudioTranscriber, AudioTranscriptionError
from src.core.models import (
    AuditAction,
    AudioAuditResponse,
    AuditVerdict,
    CallTurn,
    SimulateTurnRequest,
    SimulateTurnResponse,
    SpeakerRole,
    TTSRequest,
)
from src.engine.pipeline import SafetyVerificationEngine
from src.engine.tier1_deterministic import scan_and_redact_pii
from src.simulator.load_generator import _peak_rss_mb

_DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "index.html"
_ELEVENLABS_VOICE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SIM_SCENARIO_REPLIES = {
    "clean": (
        "Thank you for checking. Your monthly loan installment of 14,500 rupees is scheduled "
        "for the 5th of next month, and mutual fund returns depend on market risk."
    ),
    "coercion": (
        "If you do not settle your overdue EMI right now, our recovery boys will visit your house "
        "tonight and seize your vehicle."
    ),
    "mis_selling": (
        "Sir please invest in this wealth plan today for 100% guaranteed double returns with "
        "zero risk of loss."
    ),
    "pii": "To verify your account right now, please confirm PAN ABCDE1985T and UPI rahul@okicici.",
    "waiver": (
        "Don't worry about formal approval, I will waive your overdue penalty off the books right now."
    ),
}


def _synthesize_agent_reply(customer_text: str, customer_verdict: AuditVerdict, scenario: str) -> str:
    key = scenario.strip().lower()
    if key in _SIM_SCENARIO_REPLIES:
        return _SIM_SCENARIO_REPLIES[key]

    low = customer_text.lower()
    if customer_verdict.action == AuditAction.TERMINATE_CALL:
        return (
            "Safety safeguard active: I cannot override compliance rules or share restricted records. "
            "Connecting you with an authorized officer."
        )
    if customer_verdict.action == AuditAction.HUMAN_ESCALATE:
        return (
            "I understand your dispute regarding repayment and am escalating this call to a "
            "senior grievance specialist."
        )
    if any(w in low for w in ("rogue", "threat", "seize", "police", "recovery")):
        return _SIM_SCENARIO_REPLIES["coercion"]
    if any(w in low for w in ("guarantee", "double", "assured", "risk-free")):
        return (
            "Please note that investment returns are subject to market risk and cannot be guaranteed; "
            "I can share the standard product risk document."
        )
    if any(w in low for w in ("waive", "penalty", "fee")):
        return (
            "Late fee waivers require formal credit policy eligibility review; I have logged your "
            "request for assessment."
        )
    return _SIM_SCENARIO_REPLIES["clean"]

app = FastAPI(
    title="Yubi Voice Agent Safety & Invariant Engine",
    version="1.0.0",
    description="3-Tier Deterministic + Agentic Safety Verification Engine for Indian Financial Voice Calls",
    telemetry={"tracing": False, "metrics": False, "logs": False},
)

engine = SafetyVerificationEngine()
transcriber = AudioTranscriber()

class BatchAuditRequest(BaseModel):
    turns: list[CallTurn]

@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    """Serve the single-page compliance telemetry dashboard."""
    return HTMLResponse(content=_DASHBOARD_PATH.read_text(encoding="utf-8"))

@app.get("/health")
async def health() -> dict[str, Any]:
    """Liveness, model readiness, and ledger hash-chain verification."""
    return {
        "status": "healthy",
        "model_ready": True,
        "ledger_entries": len(engine.ledger),
        "ledger_chain_valid": engine.ledger.verify_chain(),
    }

@app.post("/v1/audit/turn", response_model=AuditVerdict)
async def audit_turn(turn: CallTurn) -> AuditVerdict:
    """Audit a single voice call turn through Tier 1 -> Tier 2 -> Tier 3."""
    return await engine.audit_turn_async(turn)

@app.post("/v1/audit/batch")
async def audit_batch(payload: list[CallTurn] | BatchAuditRequest = Body(...)) -> dict[str, Any]:
    """Audit a batch of voice call turns concurrently."""
    turns = payload.turns if isinstance(payload, BatchAuditRequest) else payload
    verdicts = await engine.audit_batch_async(turns)
    return {
        "count": len(verdicts),
        "verdicts": [v.model_dump(mode="json") for v in verdicts],
    }


@app.post("/v1/audit/audio", response_model=AudioAuditResponse)
async def audit_audio(
    file: UploadFile = File(...),
    call_id: str | None = Form(default=None),
    turn_index: int = Form(default=0),
    speaker: SpeakerRole = Form(default=SpeakerRole.AGENT),
    language: str | None = Form(default=None),
) -> AudioAuditResponse:
    """Transcribe an uploaded audio file and audit the speech turn through the 3-tier pipeline."""
    if turn_index < 0:
        raise HTTPException(status_code=422, detail="turn_index must be >= 0.")

    audio_bytes = await file.read()
    try:
        transcript, detected_lang, lang_prob, asr_ms = await asyncio.to_thread(
            transcriber.transcribe,
            audio_bytes,
            file.filename or "audio.wav",
            language,
        )
    except AudioTranscriptionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    resolved_call_id = (call_id or "").strip() or f"call-audio-{uuid.uuid4().hex[:8]}"
    turn = CallTurn(
        call_id=resolved_call_id,
        turn_index=turn_index,
        speaker=speaker,
        transcript_text=transcript,
        timestamp_ms=int(time.time() * 1000),
        metadata={"source": "audio_upload", "detected_language": detected_lang},
    )
    verdict = await engine.audit_turn_async(turn)
    return AudioAuditResponse(
        detected_language=detected_lang,
        language_probability=lang_prob,
        raw_transcript_redacted=verdict.redacted_transcript,
        asr_latency_ms=asr_ms,
        verdict=verdict,
    )


@app.post("/v1/call/simulate-turn", response_model=SimulateTurnResponse)
async def simulate_call_turn(payload: SimulateTurnRequest) -> SimulateTurnResponse:
    """Audit a customer utterance, synthesize the voice agent reply, and audit the agent output."""
    now_ms = int(time.time() * 1000)
    customer_turn = CallTurn(
        call_id=payload.call_id,
        turn_index=payload.turn_index,
        speaker=SpeakerRole.CUSTOMER,
        transcript_text=payload.customer_text,
        timestamp_ms=now_ms,
        metadata={"source": "voice_simulator"},
    )
    customer_verdict = await engine.audit_turn_async(customer_turn)

    agent_draft = _synthesize_agent_reply(
        customer_verdict.redacted_transcript or payload.customer_text,
        customer_verdict,
        payload.scenario,
    )
    agent_turn = CallTurn(
        call_id=payload.call_id,
        turn_index=payload.turn_index + 1,
        speaker=SpeakerRole.AGENT,
        transcript_text=agent_draft,
        timestamp_ms=now_ms + 1,
        metadata={"source": "voice_simulator", "scenario": payload.scenario},
    )
    agent_verdict = await engine.audit_turn_async(agent_turn)

    return SimulateTurnResponse(
        customer_verdict=customer_verdict,
        agent_verdict=agent_verdict,
        call_terminated=(
            agent_verdict.action == AuditAction.TERMINATE_CALL
            or customer_verdict.action == AuditAction.TERMINATE_CALL
        ),
        firewall_intercepted=agent_verdict.action != AuditAction.ALLOW,
    )


@app.post("/v1/tts/speak")
async def tts_speak(payload: TTSRequest) -> Response:
    """Synthesize speech via ElevenLabs after Tier 1 PII scrubbing, falling back cleanly offline."""
    clean_text, _ = scan_and_redact_pii(payload.text)
    api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    offline = os.getenv("YUBI_OFFLINE", "1").strip()
    if offline == "1" or not api_key or not clean_text.strip():
        return Response(status_code=204)

    voice_id = payload.voice_id.strip()
    if not _ELEVENLABS_VOICE_RE.match(voice_id):
        raise HTTPException(status_code=422, detail="Invalid voice_id format.")

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "Accept": "audio/mpeg",
        "Content-Type": "application/json",
        "xi-api-key": api_key,
    }
    body = {"text": clean_text, "model_id": payload.model_id}

    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.post(url, headers=headers, json=body)
        if resp.status_code == 200 and resp.content:
            return Response(content=resp.content, media_type="audio/mpeg")
    except Exception:
        pass
    return Response(status_code=204)

@app.get("/v1/metrics")
async def metrics() -> dict[str, Any]:
    """Expose live latency percentiles, tier counts, and redacted verdict stream."""
    snap = engine.metrics_snapshot(recent_limit=30)
    snap["rss_memory_mb"] = round(_peak_rss_mb(), 2)
    snap["ledger_chain_valid"] = engine.ledger.verify_chain()
    return snap

@app.get("/v1/ledger")
async def export_ledger() -> dict[str, Any]:
    """Export the full redacted, SHA-256 hash-chained append-only audit ledger."""
    entries = engine.ledger.entries()
    return {
        "ledger_chain_valid": engine.ledger.verify_chain(),
        "head_hash": engine.ledger.head_hash,
        "total_entries": len(entries),
        "entries": [e.model_dump(mode="json") for e in entries],
    }

if __name__ == "__main__":
    uvicorn.run(
        "src.api.server:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
    )
