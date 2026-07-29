"""
Scans a directory for video files and figures out which ones are new or
changed since the last scan, using the manifest DB as the source of truth.

Change detection is content-based, not mtime-based. mtime is easy to end up
wrong by accident (rsync -t preserves the source timestamp, `touch -d` sets
it explicitly, some backup/restore tools don't touch it at all) and easy to
end up wrong on purpose. A sampled content hash -- size plus hashes of the
first/middle/last chunks of the file -- doesn't have that failure mode: it
only changes when the actual bytes change, and it's cheap even on large
video files because it never reads the whole file.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from app.core.config import get_settings
from app.services.manifest import manifest_db

logger = logging.getLogger(__name__)


def _video_extensions() -> set[str]:
    settings = get_settings()
    return {ext.strip().lower() for ext in settings.video_extensions.split(",")}


def list_video_files(directory: str) -> list[Path]:
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")
    exts = _video_extensions()
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def compute_content_signature(path: Path, sample_bytes: int | None = None) -> str:
    """A cheap-but-reliable fingerprint of a file's actual content.

    Hashes the file size plus up to three sample_bytes-sized chunks (start,
    middle, end). For a file smaller than 2x sample_bytes, this ends up
    reading the whole thing anyway; for a large video file it reads only a
    few MB total regardless of file size. Any change to the file's bytes
    (truncation, re-encode, overwrite) changes at least one of size, the
    first chunk, or the last chunk -- a mid-file-only edit that happens to
    preserve size and the sampled regions is not something real-world video
    tooling produces.
    """
    if sample_bytes is None:
        sample_bytes = get_settings().hash_sample_bytes

    size = path.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode())

    with open(path, "rb") as f:
        h.update(f.read(sample_bytes))
        if size > sample_bytes * 2:
            f.seek(size // 2)
            h.update(f.read(sample_bytes))
        if size > sample_bytes:
            f.seek(max(0, size - sample_bytes))
            h.update(f.read(sample_bytes))

    return h.hexdigest()


def find_new_or_changed(directory: str) -> list[Path]:
    """Return video files in `directory` that are new, content-changed, or
    previously failed to ingest, per the manifest's stored content hash."""
    candidates = list_video_files(directory)
    new_or_changed = []
    for path in candidates:
        try:
            signature = compute_content_signature(path)
        except OSError:
            logger.warning("Could not read %s (locked/in-use?) -- skipping this scan", path)
            continue

        record = manifest_db.get_file_record(str(path))
        if record is None or record.get("file_hash") != signature or record["status"] == "failed":
            new_or_changed.append(path)

    logger.info(
        "Scanned %s: %d video files found, %d new/changed",
        directory, len(candidates), len(new_or_changed),
    )
    return new_or_changed
