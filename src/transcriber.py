"""
src/transcriber.py — Thread-safe Local Edge-AI Speech-to-Text Engine (OpenAI Whisper).

Converts demodulated FM broadcast audio chunks into structured CSV records with
configurable language support, anti-hallucination guardrails for RF static/fading,
and mutex-synchronized concurrent CSV persistence.
"""

from __future__ import annotations

import csv
import logging
import os
import threading
from datetime import datetime

from config import (
    BASE_DIR,
    DEFAULT_LANGUAGE,
    DEFAULT_WHISPER_MODEL,
    HALLUCINATION_PHRASES,
    NO_SPEECH_THRESHOLD,
)

logger = logging.getLogger(__name__)


class BroadcastTranscriber:
    """Offline Edge-ASR wrapper around OpenAI Whisper with RF static filtering."""

    CSV_HEADER: list[str] = ["Timestamp", "Frequency_MHz", "Audio_Path", "Transcript"]

    def __init__(
        self,
        model_size: str = DEFAULT_WHISPER_MODEL,
        csv_path: str | None = None,
        language: str = DEFAULT_LANGUAGE,
        lazy_load: bool = False,
    ) -> None:
        self.model_size: str = model_size
        self.csv_path: str | None = csv_path
        self.language: str = language
        self.model = None
        self._csv_lock: threading.Lock = threading.Lock()
        self._model_lock: threading.Lock = threading.Lock()

        if not lazy_load:
            self._ensure_model_loaded()

    def _ensure_model_loaded(self) -> None:
        if self.model is not None:
            return
        with self._model_lock:
            if self.model is None:
                import whisper  # Lazy import so headless NLP tools do not require PyTorch

                logger.info("Loading local OpenAI Whisper model ('%s')...", self.model_size)
                self.model = whisper.load_model(self.model_size)

    def _initialize_csv(self) -> None:
        """Atomically create the session CSV file with standardized English headers."""
        if not self.csv_path:
            return
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, mode="w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(self.CSV_HEADER)

    @staticmethod
    def is_valid_transcript(text: str) -> bool:
        """Filter empty outputs, RF static hallucinations, and degenerate token loops."""
        cleaned = text.strip()
        if len(cleaned) < 3:
            return False
        if cleaned.lower() in HALLUCINATION_PHRASES:
            return False
        # Reject extreme single-word repetition loops induced by carrier noise
        tokens = cleaned.lower().split()
        if len(tokens) >= 8 and len(set(tokens)) == 1:
            return False
        return True

    def transcribe(self, audio_path: str, frequency_mhz: float) -> str:
        """Run local Whisper ASR on a WAV segment and persist valid speech to CSV."""
        if not os.path.exists(audio_path) or not self.csv_path:
            return ""

        self._ensure_model_loaded()

        try:
            lang_arg = None if self.language in ("", "auto") else self.language
            result = self.model.transcribe(
                audio_path,
                fp16=False,  # CPU-safe FP32 execution on commodity edge hosts
                language=lang_arg,
                condition_on_previous_text=False,  # Prevents autoregressive hallucination loops
                no_speech_threshold=NO_SPEECH_THRESHOLD,
            )

            text = str(result.get("text", "")).strip()
            if not self.is_valid_transcript(text):
                logger.info("Discarded static/silence segment: %s", os.path.basename(audio_path))
                return ""

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            rel_path = os.path.relpath(audio_path, BASE_DIR).replace("\\", "/")

            with self._csv_lock:
                self._initialize_csv()
                with open(self.csv_path, mode="a", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow([timestamp, frequency_mhz, rel_path, text])

            logger.info("Saved transcript to '%s'", os.path.basename(self.csv_path))
            return text

        except Exception as exc:
            logger.error("ASR transcription failure on '%s': %s", audio_path, exc)
            return ""
