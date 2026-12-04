"""FastAPI compliance audit service and live telemetry dashboard."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Body, FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.core.models import AuditVerdict, CallTurn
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
