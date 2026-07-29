"""
Encodes transcript text (and user queries) into dense vectors.
Uses sentence-transformers so it stays lightweight and CPU-friendly.
"""
from __future__ import annotations

import logging

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class TextEncoder:
    def __init__(self):
        settings = get_settings()
        self.model_name = settings.text_encoder_model
        self._model = None

    def _load_model(self):
        if self._model is None:
            logger.info("Loading text encoder %s", self.model_name)
            # Real implementation:
            # from sentence_transformers import SentenceTransformer
            # self._model = SentenceTransformer(self.model_name)
            self._model = "stub-text-encoder"
        return self._model

    def encode(self, text: str) -> list[float]:
        self._load_model()
        # Real implementation:
        # return self._model.encode(text, normalize_embeddings=True).tolist()
        return [0.0] * 384  # placeholder, matches MiniLM's 384-dim output

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.encode(t) for t in texts]


text_encoder = TextEncoder()
