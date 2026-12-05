"""FastAPI compliance audit service and live telemetry dashboard."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.asr import AudioTranscriber, AudioTranscriptionError
from src.core.models import AudioAuditResponse, AuditVerdict, CallTurn, SpeakerRole
from src.engine.pipeline import SafetyVerificationEngine
from src.simulator.load_generator import _peak_rss_mb

_DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "index.html"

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
