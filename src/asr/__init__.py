"""Multilingual offline-capable speech-to-text module."""

from src.asr.transcriber import AudioTranscriber, AudioTranscriptionError

__all__ = ["AudioTranscriber", "AudioTranscriptionError"]
