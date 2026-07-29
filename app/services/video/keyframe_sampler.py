"""
Video track: samples keyframes from the video, either at a fixed interval
or on scene-change detection (whichever gives better coverage per second
of compute — scene-change is usually worth it for lecture/demo videos).
"""
from __future__ import annotations

import logging

from app.core.config import get_settings
from app.models.schemas import Keyframe

logger = logging.getLogger(__name__)


class KeyframeSampler:
    def __init__(self):
        settings = get_settings()
        self.interval_seconds = settings.keyframe_interval_seconds
        self.scene_threshold = settings.keyframe_scene_threshold

    def sample(self, video_path: str, output_dir: str) -> list[Keyframe]:
        """
        Real implementation options:
          - Fixed interval: cv2.VideoCapture + grab every N seconds
          - Scene detection: PySceneDetect (ContentDetector(threshold=...))
        Returns a list of Keyframe objects with saved frame paths.
        """
        logger.info(
            "Sampling keyframes from %s every %.1fs (stub)",
            video_path,
            self.interval_seconds,
        )
        return [
            Keyframe(timestamp=0.0, frame_path=f"{output_dir}/frame_0000.jpg", scene_id=0),
            Keyframe(timestamp=4.5, frame_path=f"{output_dir}/frame_0001.jpg", scene_id=1),
        ]


keyframe_sampler = KeyframeSampler()
