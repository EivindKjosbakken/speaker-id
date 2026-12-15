"""Who the calendar says was in the room, as hints for the labelling screen.

`web/data/attendees.json` is optional and is written by whatever has access to
the calendar — nothing in this app fetches it. Shape:

    {
      "_meta": {...},                       ignored
      "<recording id>": {
        "event_title": "Team sync",
        "start": "2026-09-16T14:30:00+02:00",
        "attendees": [{"name": ..., "email": ..., "role": ...}, ...]
      }
    }

It is only ever a *suggestion*: a chip fills the picker in, the person still says
who the voice is. A missing or unreadable file simply means no chips.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import settings

_cache: tuple[float, dict[str, Any]] | None = None


def path() -> Path:
    return settings().data_dir / "attendees.json"


def load() -> dict[str, Any]:
    """The file, re-read whenever it changes on disk."""
    global _cache
    file = path()
    try:
        stamp = file.stat().st_mtime
    except OSError:
        _cache = None
        return {}
    if _cache is not None and _cache[0] == stamp:
        return _cache[1]
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    data.pop("_meta", None)
    _cache = (stamp, data)
    return data


def chip_name(attendee: dict[str, Any]) -> str:
    """What to write on the chip.

    The display name when the calendar carried one. When it did not, the file
    holds "(domain)" in its place, which names nobody — so use the address:
    `tcw (thommessen.no)` at least tells two people from the same firm apart.
    """
    name = str(attendee.get("name") or "").strip()
    email = str(attendee.get("email") or "").strip()
    if name and not name.startswith("("):
        return name
    if email and "@" in email:
        local, _, domain = email.partition("@")
        return f"{local} ({domain})"
    return name or email or "someone"


def when(recording_id: str) -> datetime | None:
    entry = load().get(recording_id) or {}
    raw = str(entry.get("start") or entry.get("recording_start") or "")
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def meeting(recording_id: str, taken: set[str] | None = None) -> dict[str, Any] | None:
    """The calendar entry for one recording, with its chips ready to render.

    `taken` is the set of names already given to another speaker in the same
    recording: those chips are shown greyed out, because one person cannot be
    two of the voices in one meeting.
    """
    entry = load().get(recording_id)
    if not entry:
        return None
    lowered = {t.strip().lower() for t in (taken or set()) if t}
    chips = []
    for attendee in entry.get("attendees") or []:
        name = chip_name(attendee)
        chips.append(
            {
                "name": name,
                "email": attendee.get("email"),
                "role": attendee.get("role"),
                "used": name.lower() in lowered
                or str(attendee.get("name") or "").strip().lower() in lowered,
            }
        )
    return {
        "event_title": entry.get("event_title"),
        "start": entry.get("start") or entry.get("recording_start"),
        "chips": chips,
        "names": ", ".join(c["name"] for c in chips),
    }
