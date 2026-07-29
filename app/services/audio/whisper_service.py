"""
Audio track: extracts speech from the video and transcribes it with Whisper.

Swap `_transcribe_stub` for a real `whisper` / `faster-whisper` call once
you've picked a model size. Kept behind an interface so the rest of the
pipeline never has to know which STT engine is behind it.
"""
from __future__ import annotations

import logging

from app.core.config import get_settings
from app.models.schemas import TranscriptSegment

logger = logging.getLogger(__name__)


class WhisperService:
    def __init__(self):
        settings = get_settings()
        self.model_size = settings.whisper_model_size
        self.device = settings.whisper_device
        self._model = None  # lazy-loaded

    def _load_model(self):
        if self._model is None:
            logger.info("Loading Whisper model=%s device=%s", self.model_size, self.device)
            # Real implementation:
            # import whisper
            # self._model = whisper.load_model(self.model_size, device=self.device)
            self._model = "stub-whisper-model"
        return self._model

    def extract_audio(self, video_path: str) -> str:
        """Extract the audio track from a video file. Returns path to a .wav file."""
        # Real implementation would shell out to ffmpeg:
        # ffmpeg -i {video_path} -ar 16000 -ac 1 {audio_path}
        audio_path = video_path.rsplit(".", 1)[0] + ".wav"
        logger.info("Extracted audio %s -> %s (stub)", video_path, audio_path)
        return audio_path

    def transcribe(self, audio_path: str) -> list[TranscriptSegment]:
        """Run STT and return time-aligned transcript segments."""
        self._load_model()
        # Real implementation:
        # result = self._model.transcribe(audio_path, word_timestamps=True)
        # return [TranscriptSegment(start_time=s["start"], end_time=s["end"], text=s["text"])
        #         for s in result["segments"]]
        return [
            TranscriptSegment(start_time=0.0, end_time=4.5, text="[stub transcript segment 1]"),
            TranscriptSegment(start_time=4.5, end_time=9.0, text="[stub transcript segment 2]"),
        ]


whisper_service = WhisperService()
