"""
Fuses the text-track and vision-track embeddings for a chunk into a
single vector that gets written to Qdrant.

Fusion strategy is a design decision worth calling out in interviews:
- concat + linear projection (learned)      -> best quality, needs training
- weighted average after L2-normalizing both -> simple, no training, used here
- late fusion (keep separate, search both)   -> most flexible, more compute
"""
from __future__ import annotations

import logging

from app.core.config import get_settings
from app.models.schemas import Keyframe, MultimodalChunk, TranscriptSegment
from app.services.encoders.text_encoder import text_encoder
from app.services.encoders.vision_encoder import vision_encoder

logger = logging.getLogger(__name__)


class MultimodalEmbedder:
    def __init__(self):
        settings = get_settings()
        self.embedding_dim = settings.embedding_dim

    def _normalize(self, vec: list[float]) -> list[float]:
        norm = sum(v * v for v in vec) ** 0.5
        if norm == 0:
            return vec
        return [v / norm for v in vec]

    def _project_to_shared_dim(self, vec: list[float]) -> list[float]:
        """
        Real implementation: a learned nn.Linear(in_dim, embedding_dim),
        or simply pick encoders whose output dims already match.
        Stub just truncates/pads.
        """
        if len(vec) >= self.embedding_dim:
            return vec[: self.embedding_dim]
        return vec + [0.0] * (self.embedding_dim - len(vec))

    def fuse(
        self,
        transcript_segment: TranscriptSegment | None,
        keyframe: Keyframe | None,
        text_weight: float = 0.5,
    ) -> list[float]:
        text_vec = self._project_to_shared_dim(
            self._normalize(text_encoder.encode(transcript_segment.text))
        ) if transcript_segment else [0.0] * self.embedding_dim

        vision_vec = self._project_to_shared_dim(
            self._normalize(vision_encoder.encode(keyframe.frame_path))
        ) if keyframe else [0.0] * self.embedding_dim

        fused = [
            text_weight * t + (1 - text_weight) * v
            for t, v in zip(text_vec, vision_vec)
        ]
        return self._normalize(fused)

    def build_chunk(
        self,
        video_id: str,
        chunk_id: str,
        transcript_segment: TranscriptSegment | None,
        keyframe: Keyframe | None,
    ) -> MultimodalChunk:
        start = transcript_segment.start_time if transcript_segment else keyframe.timestamp
        end = transcript_segment.end_time if transcript_segment else keyframe.timestamp

        return MultimodalChunk(
            chunk_id=chunk_id,
            video_id=video_id,
            start_time=start,
            end_time=end,
            transcript=transcript_segment.text if transcript_segment else None,
            frame_path=keyframe.frame_path if keyframe else None,
            embedding=self.fuse(transcript_segment, keyframe),
        )


multimodal_embedder = MultimodalEmbedder()
