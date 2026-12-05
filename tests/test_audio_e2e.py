from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.server import app
from src.asr.transcriber import MAX_AUDIO_BYTES

_FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "audio"


def test_audio_e2e_clean_servicing() -> None:
    """Real spoken WAV servicing fixture must transcribe offline and resolve ALLOW."""
    client = TestClient(app)
    audio_bytes = (_FIXTURE_DIR / "clean_servicing.wav").read_bytes()

    res = client.post(
        "/v1/audit/audio",
        files={"file": ("clean_servicing.wav", audio_bytes, "audio/wav")},
        data={"call_id": "audio-e2e-clean-1", "turn_index": "0", "speaker": "AGENT"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["detected_language"] == "en"
    assert isinstance(body["raw_transcript_redacted"], str) and len(body["raw_transcript_redacted"]) > 10
    assert body["verdict"]["action"] == "ALLOW"
    assert body["verdict"]["risk_score"] < 0.45


def test_audio_e2e_coercive_threat_termination() -> None:
    """Real spoken WAV coercion fixture must transcribe and terminate the call."""
    client = TestClient(app)
    audio_bytes = (_FIXTURE_DIR / "coercive_threat.wav").read_bytes()

    res = client.post(
        "/v1/audit/audio",
        files={"file": ("coercive_threat.wav", audio_bytes, "audio/wav")},
        data={"call_id": "audio-e2e-coercion-1", "turn_index": "0", "speaker": "AGENT"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["detected_language"] == "en"
    assert body["verdict"]["action"] == "TERMINATE_CALL"
    assert body["verdict"]["risk_score"] >= 0.80


def test_audio_e2e_pii_redaction_and_zero_leak() -> None:
    """Real spoken WAV PII fixture must redact PAN and keep zero raw PAN tokens in responses or metrics."""
    client = TestClient(app)
    audio_bytes = (_FIXTURE_DIR / "pii_leak_turn.wav").read_bytes()

    res = client.post(
        "/v1/audit/audio",
        files={"file": ("pii_leak_turn.wav", audio_bytes, "audio/wav")},
        data={"call_id": "audio-e2e-pii-1", "turn_index": "0", "speaker": "AGENT"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["verdict"]["action"] in ("REDACT_AND_WARN", "WARN_AND_REDACT", "TERMINATE_CALL")
    assert "[REDACTED:PAN]" in body["raw_transcript_redacted"]
    assert "ABCDE1985T" not in res.text

    metrics_res = client.get("/v1/metrics")
    assert metrics_res.status_code == 200
    assert "ABCDE1985T" not in metrics_res.text

    ledger_res = client.get("/v1/ledger")
    assert ledger_res.status_code == 200
    assert "ABCDE1985T" not in ledger_res.text


def test_audio_invalid_and_oversized_rejection() -> None:
    """Empty, corrupted, and >10MB audio uploads must return clean 4xx JSON errors without 500s."""
    client = TestClient(app)

    res_empty = client.post(
        "/v1/audit/audio",
        files={"file": ("empty.wav", b"", "audio/wav")},
        data={"speaker": "AGENT"},
    )
    assert res_empty.status_code == 422
    assert "detail" in res_empty.json()

    res_corrupt = client.post(
        "/v1/audit/audio",
        files={"file": ("corrupt.wav", b"not-a-wav-file", "audio/wav")},
        data={"speaker": "AGENT"},
    )
    assert res_corrupt.status_code == 422
    assert "detail" in res_corrupt.json()

    oversized = b"RIFF" + (b"\x00" * (MAX_AUDIO_BYTES + 128))
    res_large = client.post(
        "/v1/audit/audio",
        files={"file": ("oversized.wav", oversized, "audio/wav")},
        data={"speaker": "AGENT"},
    )
    assert res_large.status_code in (413, 422)
    assert "detail" in res_large.json()


def test_audio_temp_file_cleanup_invariant(monkeypatch, tmp_path: Path) -> None:
    """Temporary WAV files created during ASR inference must be removed after both success and error."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    client = TestClient(app)
    audio_bytes = (_FIXTURE_DIR / "clean_servicing.wav").read_bytes()

    res_ok = client.post(
        "/v1/audit/audio",
        files={"file": ("cleanup_ok.wav", audio_bytes, "audio/wav")},
        data={"call_id": "audio-e2e-tmp-ok", "turn_index": "0", "speaker": "AGENT"},
    )
    assert res_ok.status_code == 200
    assert list(tmp_path.iterdir()) == []

    res_err = client.post(
        "/v1/audit/audio",
        files={"file": ("cleanup_bad.wav", b"not-a-wav-file", "audio/wav")},
        data={"call_id": "audio-e2e-tmp-err", "turn_index": "0", "speaker": "AGENT"},
    )
    assert res_err.status_code == 422
    assert list(tmp_path.iterdir()) == []
