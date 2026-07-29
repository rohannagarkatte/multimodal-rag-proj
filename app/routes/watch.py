from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.models.schemas import (
    ManifestEntry,
    WatchDirectoryRequest,
    WatchedDirectory,
)
from app.services.discovery import directory_scanner
from app.services.manifest import manifest_db
from app.tasks import scan_watched_directories

router = APIRouter(prefix="/watch", tags=["watch"])


@router.post("", response_model=WatchedDirectory)
async def add_watched_directory(request: WatchDirectoryRequest):
    """Register a directory to be scanned daily, and kick off an immediate
    scan so newly added folders don't wait until the next scheduled run."""
    try:
        directory_scanner.list_video_files(request.directory_path)  # validates it's a real dir
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    manifest_db.add_watched_dir(request.directory_path)
    scan_watched_directories.delay()
    return WatchedDirectory(path=request.directory_path)


@router.get("", response_model=list[WatchedDirectory])
async def list_watched_directories():
    return [WatchedDirectory(path=p) for p in manifest_db.list_watched_dirs()]


@router.delete("")
async def remove_watched_directory(request: WatchDirectoryRequest):
    manifest_db.remove_watched_dir(request.directory_path)
    return {"removed": request.directory_path}


@router.post("/scan-now", response_model=dict)
async def trigger_scan_now():
    """Manually trigger the same job Celery Beat runs daily."""
    task = scan_watched_directories.delay()
    return {"task_id": task.id, "status": "scan queued"}


@router.get("/manifest", response_model=list[ManifestEntry])
async def get_manifest():
    """All known files and their ingestion status -- backs the UI table."""
    return [
        ManifestEntry(
            path=row["path"],
            video_id=row["video_id"],
            status=row["status"],
            last_ingested_at=row["last_ingested_at"],
        )
        for row in manifest_db.list_all_files()
    ]
