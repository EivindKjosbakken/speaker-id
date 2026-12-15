"""Versioned, copy-only speaker-attributed transcript exports.

The source audio, engine output and SQLite rows are never modified. Each run
writes a new version and atomically points ``current`` at it. A gbrain-ready
copy is emitted only for meetings whose non-noise speakers all have names.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import recordings, transcripts
from .config import settings


def slugify(value: str, limit: int = 70) -> str:
    value = value.casefold().encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    return (value or "untitled")[:limit]


def _yaml(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def identity_status(recording_id: str) -> tuple[str, list[str]]:
    unresolved = [
        row["speaker_id"]
        for row in recordings.speakers(recording_id)
        if row.get("resolution") != "noise" and not row.get("person_name")
    ]
    return ("complete" if not unresolved else "partial", unresolved)


def brain_markdown(recording_id: str) -> str:
    record = recordings.get(recording_id) or {}
    title = str(record.get("source_title") or record.get("title") or record.get("filename") or recording_id)
    date = str(record.get("recorded_at") or title[:10])[:10]
    status, unresolved = identity_status(recording_id)
    frontmatter = [
        "---",
        f"title: {_yaml(title)}",
        "type: meeting transcript",
        f"date: {_yaml(date)}",
        f"url: {_yaml(str(record.get('source_url') or ''))}",
        'tags: ["meeting", "speaker-attributed", "canonical"]',
        f"canonical_source_id: {_yaml(str(record.get('source_id') or ''))}",
        f"canonical_recording_id: {_yaml(recording_id)}",
        f"identity_status: {_yaml(status)}",
        "---",
        "",
    ]
    body = transcripts.markdown(recording_id)
    if unresolved:
        body += "\n\n> Identity incomplete: " + ", ".join(unresolved) + ".\n"
    return "\n".join(frontmatter) + body.rstrip() + "\n"


def _write(path: Path, text: str, *, root: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    raw = text.encode("utf-8")
    return {
        "path": str(path.relative_to(root)),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def export(
    output: Path,
    *,
    from_date: str,
    to_date: str,
    exceptions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Export completed, source-linked recordings in the inclusive date range."""
    generated = datetime.now(timezone.utc)
    version = generated.strftime("%Y-%m-%dT%H-%M-%SZ")
    output.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{version}-", dir=output))
    entries: list[dict[str, Any]] = []

    try:
        with sqlite3.connect(settings().sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM recordings WHERE status = 'done' AND source_id IS NOT NULL "
                "AND substr(recorded_at,1,10) >= ? AND substr(recorded_at,1,10) <= ? "
                "ORDER BY recorded_at, source_id",
                (from_date, to_date),
            ).fetchall()

        for raw in rows:
            record = dict(raw)
            recording_id = record["id"]
            page_id = record["source_id"]
            status, unresolved = identity_status(recording_id)
            record_dir = staging / "records" / page_id
            files = {
                "markdown": _write(
                    record_dir / "transcript.md", transcripts.markdown(recording_id), root=staging
                ),
                "json": _write(
                    record_dir / "transcript.json",
                    json.dumps(transcripts.as_json(recording_id), ensure_ascii=False, indent=2) + "\n",
                    root=staging,
                ),
                "srt": _write(
                    record_dir / "transcript.srt", transcripts.srt(recording_id), root=staging
                ),
            }
            brain_file = None
            if status == "complete":
                source_title = str(record.get("source_title") or record.get("title") or "meeting")
                name = f"{slugify(source_title)}-{page_id.replace('-', '')[:8]}.md"
                brain_file = _write(
                    staging / "brain" / name, brain_markdown(recording_id), root=staging
                )
            entries.append(
                {
                    "sourceId": page_id,
                    "sourceUrl": record.get("source_url"),
                    "recordedAt": record.get("recorded_at"),
                    "recordingId": recording_id,
                    "title": record.get("title"),
                    "sourceTitle": record.get("source_title"),
                    "identityStatus": status,
                    "unresolvedSpeakers": unresolved,
                    "files": files,
                    "brainFile": brain_file,
                }
            )

        manifest = {
            "schemaVersion": 1,
            "generatedAt": generated.isoformat(),
            "fromDate": from_date,
            "toDate": to_date,
            "sourceDatabase": str(settings().sqlite_path),
            "copyOnly": True,
            "meetings": len(entries),
            "canonicalForBrain": sum(e["identityStatus"] == "complete" for e in entries),
            "partialIdentity": sum(e["identityStatus"] != "complete" for e in entries),
            "exceptions": exceptions or [],
            "entries": entries,
        }
        _write(
            staging / "manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            root=staging,
        )
        destination = output / version
        staging.rename(destination)
        current_tmp = output / ".current-tmp"
        current_tmp.unlink(missing_ok=True)
        current_tmp.symlink_to(destination.name, target_is_directory=True)
        current_tmp.replace(output / "current")
        return {**manifest, "version": version, "directory": str(destination)}
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
