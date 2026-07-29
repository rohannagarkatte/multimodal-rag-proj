"""
Encodes keyframes into dense vectors in the SAME embedding space as text,
so audio-derived and vision-derived chunks can be searched together.
CLIP is the standard choice here because its image and text towers are
already aligned.
"""
from __future__ import annotations

import logging

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class VisionEncoder:
    def __init__(self):
        settings = get_settings()
        self.model_name = settings.vision_encoder_model
        self._model = None
        self._processor = None

    def _load_model(self):
        if self._model is None:
            logger.info("Loading vision encoder %s", self.model_name)
            # Real implementation:
            # from transformers import CLIPModel, CLIPProcessor
            # self._model = CLIPModel.from_pretrained(self.model_name)
            # self._processor = CLIPProcessor.from_pretrained(self.model_name)
            self._model = "stub-vision-encoder"
        return self._model

    def encode(self, frame_path: str) -> list[float]:
        self._load_model()
        # Real implementation:
        # image = Image.open(frame_path)
        # inputs = self._processor(images=image, return_tensors="pt")
        # return self._model.get_image_features(**inputs).squeeze().tolist()
        return [0.0] * 512  # placeholder, matches CLIP ViT-B/32 output dim

    def encode_batch(self, frame_paths: list[str]) -> list[list[float]]:
        return [self.encode(p) for p in frame_paths]


vision_encoder = VisionEncoder()
