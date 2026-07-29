from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException

from app.models.schemas import IngestRequest, IngestResponse, IngestStatus
from app.tasks import ingest_video_task
from app.workers.ingestion_worker import get_status

router = APIRouter(prefix="/ingest", tags=["ingest"])


@router.post("", response_model=IngestResponse)
async def ingest_video(request: IngestRequest):
    video_id = request.video_id or uuid.uuid4().hex
    ingest_video_task.delay(video_id, request.video_url)
    return IngestResponse(video_id=video_id, status=IngestStatus.QUEUED)


@router.get("/{video_id}/status", response_model=IngestResponse)
async def ingest_status(video_id: str):
    status = get_status(video_id)
    if status is None:
        raise HTTPException(status_code=404, detail="video_id not found")
    return IngestResponse(video_id=video_id, status=status)
