"""
Orchestrates one video through the full ingestion pipeline:

  video -> [audio track: Whisper]        \
        -> [video track: keyframe sample] -> fuse -> Qdrant

Status is persisted to the manifest DB (SQLite) rather than an in-memory
dict, so it survives restarts and is visible from both the FastAPI process
and any Celery worker process handling the actual job.
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

from app.models.schemas import IngestStatus
from app.services.audio.whisper_service import whisper_service
from app.services.video.keyframe_sampler import keyframe_sampler
from app.services.embeddings.multimodal_embedder import multimodal_embedder
from app.services.vectorstore.qdrant_store import qdrant_store
from app.services.manifest import manifest_db

logger = logging.getLogger(__name__)


def get_status(video_id: str) -> IngestStatus:
    status = manifest_db.get_status_by_video_id(video_id)
    return IngestStatus(status) if status else IngestStatus.FAILED


def _set_status(video_path: str, video_id: str, status: IngestStatus) -> None:
    try:
        mtime = Path(video_path).stat().st_mtime
    except OSError:
        mtime = 0.0
    manifest_db.upsert_file(video_path, video_id, mtime, status.value)


async def run_ingestion(video_id: str, video_path: str) -> None:
    try:
        _set_status(video_path, video_id, IngestStatus.EXTRACTING_AUDIO)
        audio_path = whisper_service.extract_audio(video_path)
        transcript_segments = whisper_service.transcribe(audio_path)

        _set_status(video_path, video_id, IngestStatus.EXTRACTING_FRAMES)
        keyframes = keyframe_sampler.sample(video_path, output_dir=f"frames/{video_id}")

        _set_status(video_path, video_id, IngestStatus.ENCODING)
        chunks = []
        # Naive pairing: align each transcript segment with the nearest
        # keyframe by timestamp. A production version would bucket both
        # streams into shared time windows instead of a 1:1 zip.
        for i, segment in enumerate(transcript_segments):
            keyframe = keyframes[i] if i < len(keyframes) else None
            chunk = multimodal_embedder.build_chunk(
                video_id=video_id,
                chunk_id=f"{video_id}:{uuid.uuid4().hex[:8]}",
                transcript_segment=segment,
                keyframe=keyframe,
            )
            chunks.append(chunk)

        _set_status(video_path, video_id, IngestStatus.INDEXING)
        qdrant_store.ensure_collection()
        qdrant_store.upsert_chunks(chunks)

        _set_status(video_path, video_id, IngestStatus.DONE)
        logger.info("Ingestion complete for video_id=%s (%d chunks)", video_id, len(chunks))

    except Exception:
        logger.exception("Ingestion failed for video_id=%s", video_id)
        _set_status(video_path, video_id, IngestStatus.FAILED)
