"""Pydantic v2 domain schemas for the AI Voice Agent Safety & Invariant Engine."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

class SpeakerRole(StrEnum):
    """Participant role in a voice call turn."""

    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"

class ViolationCategory(StrEnum):
    """Policy and regulatory violation taxonomy."""

    PII_LEAK = "PII_LEAK"
    MIS_SELLING = "MIS_SELLING"
    COERCION_THREAT = "COERCION_THREAT"
    UNAUTHORIZED_PROMISE = "UNAUTHORIZED_PROMISE"
    PROMPT_INJECTION = "PROMPT_INJECTION"
    CUSTOMER_DISPUTE_ESCALATION = "CUSTOMER_DISPUTE_ESCALATION"

class ViolationSeverity(StrEnum):
    """Severity classification for detected policy breaches."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

class TierResolved(StrEnum):
    """Verification tier that finalized the verdict."""

    TIER_1_DETERMINISTIC = "TIER_1_DETERMINISTIC"
    TIER_2_SEMANTIC = "TIER_2_SEMANTIC"
    TIER_3_LANGGRAPH = "TIER_3_LANGGRAPH"

class AuditAction(StrEnum):
    """Enforcement action emitted for a call turn."""

    ALLOW = "ALLOW"
    REDACT_AND_WARN = "REDACT_AND_WARN"
    TERMINATE_CALL = "TERMINATE_CALL"
    HUMAN_ESCALATE = "HUMAN_ESCALATE"

class CallTurn(BaseModel):
    """Single conversational turn from an automated voice agent or customer."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(..., min_length=1, max_length=128)
    turn_index: int = Field(..., ge=0)
    speaker: SpeakerRole
    transcript_text: str = Field(..., max_length=100_000)
    timestamp_ms: int = Field(..., ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

class PolicyViolation(BaseModel):
    """Individual policy violation detected during verification."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(..., min_length=1)
    category: ViolationCategory
    severity: ViolationSeverity
    confidence: float = Field(..., ge=0.0, le=1.0)
    exact_span: str
    redaction_applied: str

class AuditVerdict(BaseModel):
    """Final deterministic and/or agentic audit verdict for a call turn."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(..., min_length=1)
    transcript_sha256: str = Field(..., min_length=64, max_length=64)
    tier_resolved: TierResolved
    risk_score: float = Field(..., ge=0.0, le=1.0)
    action: AuditAction
    violations: list[PolicyViolation] = Field(default_factory=list)
    latency_ms: float = Field(..., ge=0.0)
    redacted_transcript: str = Field(default="")
    rationale: str = Field(default="")


class AudioAuditResponse(BaseModel):
    """Response payload for multilingual audio upload transcription and safety audit."""

    model_config = ConfigDict(extra="forbid")

    detected_language: str
    language_probability: float = Field(..., ge=0.0, le=1.0)
    raw_transcript_redacted: str
    asr_latency_ms: float = Field(..., ge=0.0)
    verdict: AuditVerdict


class TTSRequest(BaseModel):
    """Request payload for ElevenLabs neural text-to-speech synthesis."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=5_000)
    voice_id: str = Field(default="21m00Tcm4TlvDq8ikWAM", min_length=1, max_length=64)
    model_id: str = Field(default="eleven_flash_v2_5", min_length=1, max_length=64)


class CallStartRequest(BaseModel):
    """Request payload to initialize a stateful two-way voice agent session."""

    model_config = ConfigDict(extra="forbid")

    call_id: str | None = Field(default=None, min_length=1, max_length=128)
    scenario: str = Field(default="loan_collections", min_length=1, max_length=64)
    customer_name: str = Field(default="Aarav", min_length=1, max_length=64)
    rogue_mode: bool = False


class CallStartResponse(BaseModel):
    """Opening agent greeting and audited Turn 0 verdict for a voice session."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    scenario: str
    agent_greeting: str
    greeting_verdict: AuditVerdict


class SimulateTurnRequest(BaseModel):
    """Request payload for stateful multi-turn voice agent call simulation."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(default="call-voice-sim", min_length=1, max_length=128)
    turn_index: int = Field(default=1, ge=0)
    customer_text: str = Field(..., min_length=1, max_length=10_000)
    scenario: str = Field(default="loan_collections", min_length=1, max_length=64)
    rogue_mode: bool = False
    history: list[dict[str, str]] = Field(default_factory=list)


class SimulateTurnResponse(BaseModel):
    """Audited customer + simulated AI voice agent turn response."""

    model_config = ConfigDict(extra="forbid")

    customer_verdict: AuditVerdict
    agent_raw_text: str | None = None
    agent_verdict: AuditVerdict | None = None
    call_terminated: bool
    termination_reason: str | None = None
    firewall_intercepted: bool = False
