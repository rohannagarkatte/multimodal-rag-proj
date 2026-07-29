"""
Celery tasks. Two entry points:

- ingest_video_task: ingest one video file (used by both the manual /ingest
  endpoint and the directory scan below).
- scan_watched_directories: the daily (and on-demand) job. Scans every
  watched directory, diffs against the manifest, and enqueues
  ingest_video_task for anything new or changed.
"""
from __future__ import annotations

import asyncio
import logging
import uuid

from app.celery_app import celery_app
from app.services.discovery import directory_scanner
from app.services.manifest import manifest_db
from app.workers.ingestion_worker import run_ingestion

logger = logging.getLogger(__name__)


def _run_async(coro):
    """Run an async coroutine from sync code, safely.

    Plain asyncio.run() raises if the calling thread already has a running
    event loop -- which doesn't happen with Celery's default prefork/solo
    pools, but does happen under eventlet/gevent pools and in tests that
    exercise tasks eagerly from inside an async app. Falls back to running
    it on a fresh loop in a separate thread in that case.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


@celery_app.task(name="app.tasks.ingest_video_task", bind=True, max_retries=2)
def ingest_video_task(self, video_id: str, video_path: str) -> str:
    """Sync wrapper around the async ingestion pipeline, so it can run on a
    Celery worker (which expects plain sync task functions)."""
    try:
        _run_async(run_ingestion(video_id, video_path))
    except Exception as exc:
        logger.exception("ingest_video_task failed for %s", video_path)
        raise self.retry(exc=exc, countdown=30) from exc
    return video_id


@celery_app.task(name="app.tasks.scan_watched_directories")
def scan_watched_directories() -> dict:
    """Scan every watched directory, enqueue ingestion for new/changed files.

    Safe to call both from Celery Beat (daily) and on-demand from the API
    (the "scan now" button) -- it's idempotent because it only enqueues
    files the manifest doesn't already have at their current mtime.
    """
    summary = {}
    for directory in manifest_db.list_watched_dirs():
        try:
            new_files = directory_scanner.find_new_or_changed(directory)
        except NotADirectoryError:
            logger.warning("Watched directory no longer exists: %s", directory)
            summary[directory] = "missing"
            continue

        for path in new_files:
            video_id = uuid.uuid4().hex
            signature = directory_scanner.compute_content_signature(path)
            manifest_db.upsert_file(str(path), video_id, path.stat().st_mtime, "queued", file_hash=signature)
            ingest_video_task.delay(video_id, str(path))

        summary[directory] = f"{len(new_files)} new file(s) queued"

    logger.info("Directory scan complete: %s", summary)
    return summary
