"""Thread-safe multilingual speech-to-text transcriber backed by faster-whisper INT8."""

from __future__ import annotations

import argparse
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

MAX_AUDIO_BYTES = 10 * 1024 * 1024
SUPPORTED_AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac"})
DEFAULT_WHISPER_DIR = Path(
    os.environ.get("WHISPER_DOWNLOAD_ROOT", str(Path(__file__).resolve().parents[2] / "models" / "whisper"))
)


def _ensure_pyav_compat() -> None:
    """Strip legacy metadata_errors kwarg removed in PyAV 19 when called by faster-whisper."""
    import av

    if getattr(av.open, "_yubi_compat_wrapped", False):
        return
    orig_open = av.open

    def _compat_open(*args: Any, **kwargs: Any) -> Any:
        try:
            return orig_open(*args, **kwargs)
        except TypeError as exc:
            if "metadata_errors" in kwargs and "metadata_errors" in str(exc):
                cleaned = dict(kwargs)
                cleaned.pop("metadata_errors", None)
                return orig_open(*args, **cleaned)
            raise

    _compat_open._yubi_compat_wrapped = True
    av.open = _compat_open


class AudioTranscriptionError(ValueError):
    """Raised when uploaded audio is empty, oversized, corrupt, or unintelligible."""


class AudioTranscriber:
    """Thread-safe singleton wrapping faster-whisper CPU INT8 inference."""

    _instance: AudioTranscriber | None = None
    _instance_lock = threading.RLock()

    def __new__(cls) -> AudioTranscriber:
        with cls._instance_lock:
            if cls._instance is None:
                inst = super().__new__(cls)
                inst._model = None
                inst._model_lock = threading.RLock()
                inst._model_size = os.environ.get("WHISPER_MODEL_SIZE", "base").strip() or "base"
                inst._download_root = Path(
                    os.environ.get("WHISPER_DOWNLOAD_ROOT", str(DEFAULT_WHISPER_DIR))
                )
                inst._offline = os.environ.get("YUBI_OFFLINE", "").strip() == "1"
                cls._instance = inst
            return cls._instance

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                _ensure_pyav_compat()
                from faster_whisper import WhisperModel

                self._download_root.mkdir(parents=True, exist_ok=True)
                self._model = WhisperModel(
                    self._model_size,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=2,
                    num_workers=1,
                    download_root=str(self._download_root),
                    local_files_only=self._offline,
                )
            return self._model

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str | None = None,
    ) -> tuple[str, str, float, float]:
        """Transcribe uploaded audio bytes natively without translation.

        Returns:
            (transcript_text, detected_language, language_probability, asr_latency_ms)
        """
        if not audio_bytes:
            raise AudioTranscriptionError("Uploaded audio file is empty.")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise AudioTranscriptionError("Uploaded audio file exceeds 10 MB limit.")

        ext = Path(filename or "audio.wav").suffix.lower() or ".wav"
        if ext not in SUPPORTED_AUDIO_EXTENSIONS:
            raise AudioTranscriptionError(
                f"Unsupported audio format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}."
            )

        lang = language.strip().lower() if language else None
        if lang in ("", "auto"):
            lang = None
        if lang is not None and lang not in ("en", "hi"):
            raise AudioTranscriptionError("Unsupported language hint. Use 'en', 'hi', or omit for auto-detect.")

        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            t0 = time.perf_counter()
            model = self._get_model()
            segments, info = model.transcribe(
                tmp_path,
                language=lang,
                task="transcribe",
                beam_size=1,
                vad_filter=True,
            )
            transcript = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
            asr_latency_ms = (time.perf_counter() - t0) * 1000.0

            if not transcript:
                raise AudioTranscriptionError("No intelligible speech detected in uploaded audio.")

            detected_lang = getattr(info, "language", None) or lang or "en"
            lang_prob = float(getattr(info, "language_probability", 1.0) or 0.0)
            lang_prob = max(0.0, min(1.0, lang_prob))
            return transcript, str(detected_lang), round(lang_prob, 4), round(asr_latency_ms, 2)
        except AudioTranscriptionError:
            raise
        except Exception as exc:
            raise AudioTranscriptionError(f"Corrupt or unreadable audio file: {exc}") from exc
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-cache Whisper INT8 model weights offline.")
    parser.add_argument("--prebuild", action="store_true", help="Download Whisper model to local cache.")
    args = parser.parse_args()
    if args.prebuild:
        transcriber = AudioTranscriber()
        transcriber._offline = False
        transcriber._get_model()
        print(f"Pre-cached Whisper '{transcriber._model_size}' INT8 model at {transcriber._download_root}")
