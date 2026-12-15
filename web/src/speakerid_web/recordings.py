"""Everything the app knows about one uploaded recording.

Layout under `web/data/recordings/<id>/`::

    original.<ext>        exactly the bytes that were uploaded
    audio-16k.wav         our working audio (16 kHz mono), all clips cut from it
    engine/               the CLI's own output directory (result.json, transcript.md, ...)
    engine.log            everything the CLI printed, tailed by the status page
    clips/SPEAKER_XX.wav  3-10 s to listen to on the review page
    voice/SPEAKER_XX.wav  up to 60 s used for enrolment and re-matching
    normalised.json       the engine's result mapped onto one shape
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import audio, engines, tasks
from . import db as store
from . import people as people_db
from .config import settings

TERMINAL = ("done", "failed")

# Resolutions that mean "this speaker has a name the user stands behind".
SETTLED = ("named", "confirmed")
UNKNOWN_IDENTITY_NOTE = "identity unknown:"

# Enrolment is read-modify-write across two JSON databases, and the review page
# can fire two of them at once (a double click on ✓ Correct). One at a time.
_ENROL_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
def directory(recording_id: str) -> Path:
    return settings().recordings_dir / recording_id


def wav_path(recording_id: str) -> Path:
    return directory(recording_id) / "audio-16k.wav"


def clip_path(recording_id: str, speaker_id: str) -> Path:
    return directory(recording_id) / "clips" / f"{speaker_id}.wav"


def voice_path(recording_id: str, speaker_id: str) -> Path:
    return directory(recording_id) / "voice" / f"{speaker_id}.wav"


def log_path(recording_id: str) -> Path:
    return directory(recording_id) / "engine.log"


def engine_dir(recording_id: str) -> Path:
    return directory(recording_id) / "engine"


def _stored_clip(recording_id: str, speaker_id: str) -> str | None:
    with store.tx(settings().sqlite_path) as conn:
        row = conn.execute(
            "SELECT clip_path FROM speakers WHERE recording_id = ? AND speaker_id = ?",
            (recording_id, speaker_id),
        ).fetchone()
    return str(row["clip_path"]) if row and row["clip_path"] else None


_MISSING = object()


def clip_for(recording_id: str, speaker_id: str, stored: Any = _MISSING) -> Path | None:
    """Something to listen to for this speaker, wherever it ended up.

    Ours first — cut from our own 16 kHz audio, which every speaker should have.
    A speaker the ASR returned no turns for has none, because the cuts are
    derived from the transcript; the CLI may still have cut one of its own from
    the diarization, so fall back to that, and to the 60 s enrolment sample last.
    """
    ours = clip_path(recording_id, speaker_id)
    if ours.is_file():
        return ours
    if stored is _MISSING:
        stored = _stored_clip(recording_id, speaker_id)
    candidates = [stored, engine_dir(recording_id) / "clips" / f"{speaker_id}.wav",
                  voice_path(recording_id, speaker_id)]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


# --------------------------------------------------------------------------- #
# reads
# --------------------------------------------------------------------------- #
def create(
    filename: str,
    engine: str,
    language: str,
    title: str | None = None,
    *,
    source_id: str | None = None,
    source_title: str | None = None,
    source_url: str | None = None,
    recorded_at: str | None = None,
) -> str:
    recording_id = uuid.uuid4().hex[:12]
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "INSERT INTO recordings (id, filename, title, engine, language, status, stage,"
            " created_at, source_id, source_title, source_url, recorded_at)"
            " VALUES (?,?,?,?,?,'queued','waiting for the worker',?,?,?,?,?)",
            (
                recording_id, filename, title or None, engine, language, time.time(),
                source_id or None, source_title or None, source_url or None, recorded_at or None,
            ),
        )
    directory(recording_id).mkdir(parents=True, exist_ok=True)
    return recording_id


def get_by_source_id(source_id: str) -> dict[str, Any] | None:
    if not source_id:
        return None
    with store.tx(settings().sqlite_path) as conn:
        row = conn.execute("SELECT * FROM recordings WHERE source_id = ?", (source_id,)).fetchone()
    return dict(row) if row is not None else None


def display_title(record: dict[str, Any]) -> str:
    """What to call this recording: the uploader's own title, else the filename."""
    return str(record.get("title") or record.get("filename") or record.get("id") or "")


TRAILING_RECORDED_AT = re.compile(
    r"\s+\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)


def meeting_display_title(record: dict[str, Any]) -> str:
    """A readable library title without the importer's duplicate ISO timestamp."""
    return TRAILING_RECORDED_AT.sub("", display_title(record)).strip()


def identity_unknown(speaker: dict[str, Any]) -> bool:
    """True when a human voice still lacks a real identity.

    Some legacy reviews assigned readable role labels, such as an attendee's
    company, and then marked the row settled.  Those are useful transcript
    labels but are not known people.  An explicit note keeps that distinction
    independent from wording while still recognizing genuinely unnamed rows.
    """
    if speaker.get("resolution") == "noise":
        return False
    note = str(speaker.get("note") or "").strip().casefold()
    if note.startswith(UNKNOWN_IDENTITY_NOTE):
        return True
    return display_name(speaker) == speaker.get("speaker_id")


def unknown_identity_key(speaker: dict[str, Any]) -> str:
    """Stable key for counting one unknown person across several meetings."""
    name = str(speaker.get("person_name") or "").strip().casefold()
    if name:
        return name
    return f"{speaker.get('recording_id')}:{speaker.get('speaker_id')}"


def get(recording_id: str) -> dict[str, Any] | None:
    with store.tx(settings().sqlite_path) as conn:
        row = conn.execute("SELECT * FROM recordings WHERE id = ?", (recording_id,)).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["display_title"] = display_title(item)
    return item


def listing(limit: int = 50) -> list[dict[str, Any]]:
    with store.tx(settings().sqlite_path) as conn:
        rows = conn.execute(
            "SELECT * FROM recordings ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        speaker_rows = conn.execute(
            "SELECT recording_id, speaker_id, person_name, decision, resolution FROM speakers"
        ).fetchall()
    by_recording: dict[str, list[dict[str, Any]]] = {}
    for row in speaker_rows:
        by_recording.setdefault(row["recording_id"], []).append(dict(row))
    out = []
    for row in rows:
        item = dict(row)
        item["display_title"] = display_title(item)
        speakers = by_recording.get(item["id"], [])
        item["speaker_count"] = len(speakers)
        item["named"] = sorted(
            {s["person_name"] for s in speakers if s["person_name"] and s["resolution"] != "noise"}
        )
        item["unresolved"] = sum(
            1
            for s in speakers
            if s["decision"] in ("unknown", "suggested") and not s["resolution"]
        )
        item["to_confirm"] = sum(
            1 for s in speakers if s["decision"] == "auto" and not s["resolution"]
        )
        out.append(item)
    return out


def meeting_library() -> list[dict[str, Any]]:
    """One canonical row for every dated meeting in the local archive.

    The archive also contains untitled import attempts, short test clips and a
    deliberately preserved ``SUPERSEDED COPY``.  Those are recordings, but not
    additional meetings.  A dated title is the stable marker used by the archive
    import, and exact duplicate attempts are folded into one entry here.
    """
    with store.tx(settings().sqlite_path) as conn:
        rows = conn.execute(
            "SELECT * FROM recordings WHERE title GLOB '????-??-?? — *'"
        ).fetchall()
        speaker_rows = conn.execute(
            "SELECT recording_id, speaker_id, person_name, decision, resolution, note"
            " FROM speakers"
        ).fetchall()
        turn_rows = conn.execute(
            "SELECT recording_id, COUNT(*) AS turns FROM segments GROUP BY recording_id"
        ).fetchall()

    by_recording: dict[str, list[dict[str, Any]]] = {}
    for row in speaker_rows:
        by_recording.setdefault(str(row["recording_id"]), []).append(dict(row))
    turns = {str(row["recording_id"]): int(row["turns"]) for row in turn_rows}

    # Prefer a successful/source-linked attempt when an exact title was imported
    # more than once.  The losing attempt remains untouched in SQLite/on disk.
    canonical: dict[str, dict[str, Any]] = {}
    attempts: dict[str, int] = {}
    for row in rows:
        item = dict(row)
        title = str(item["title"])
        attempts[title] = attempts.get(title, 0) + 1
        priority = (
            item["status"] == "done",
            bool(item.get("source_id")),
            float(item.get("created_at") or 0),
        )
        current = canonical.get(title)
        if current is None or priority > current["_priority"]:
            item["_priority"] = priority
            canonical[title] = item

    out: list[dict[str, Any]] = []
    for title, item in canonical.items():
        speakers = by_recording.get(str(item["id"]), [])
        people = sorted(
            {
                str(s["person_name"])
                for s in speakers
                if s.get("person_name") and s.get("resolution") != "noise"
            },
            key=str.casefold,
        )
        unknown_speakers = [s for s in speakers if identity_unknown(s)]
        item.pop("_priority", None)
        item["display_title"] = meeting_display_title(item)
        item["meeting_date"] = title[:10]
        item["participants"] = people
        item["voice_count"] = sum(1 for s in speakers if s.get("resolution") != "noise")
        item["unknown_voice_count"] = len(unknown_speakers)
        item["unknown_people"] = sorted(
            {display_name(s) for s in unknown_speakers}, key=str.casefold
        )
        item["unknown_identity_keys"] = {
            unknown_identity_key(s) for s in unknown_speakers
        }
        item["turn_count"] = turns.get(str(item["id"]), 0)
        item["attempt_count"] = attempts[title]
        item["identity_complete"] = item["status"] == "done" and not unknown_speakers
        out.append(item)
    return sorted(
        out,
        key=lambda item: (str(item["meeting_date"]), float(item.get("created_at") or 0)),
        reverse=True,
    )


def meeting_summary(recording_id: str) -> dict[str, Any] | None:
    """The library metadata for one canonical meeting id."""
    return next((item for item in meeting_library() if item["id"] == recording_id), None)


def speakers(recording_id: str) -> list[dict[str, Any]]:
    with store.tx(settings().sqlite_path) as conn:
        rows = conn.execute(
            "SELECT * FROM speakers WHERE recording_id = ? ORDER BY speech_seconds DESC",
            (recording_id,),
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["all_scores"] = json.loads(item.get("all_scores") or "[]")
        item["display_name"] = display_name(item)
        item["has_clip"] = clip_for(recording_id, item["speaker_id"], item["clip_path"]) is not None
        out.append(item)
    return out


def speaker(recording_id: str, speaker_id: str) -> dict[str, Any] | None:
    for row in speakers(recording_id):
        if row["speaker_id"] == speaker_id:
            return row
    return None


def segments(recording_id: str) -> list[dict[str, Any]]:
    with store.tx(settings().sqlite_path) as conn:
        rows = conn.execute(
            "SELECT * FROM segments WHERE recording_id = ? ORDER BY idx", (recording_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def display_name(speaker: dict[str, Any]) -> str:
    if speaker.get("resolution") == "noise":
        return "noise / not a person"
    if speaker.get("person_name") and (
        speaker.get("decision") in ("auto", "labeled") or speaker.get("resolution") in SETTLED
    ):
        return str(speaker["person_name"])
    return str(speaker["speaker_id"])


def transcript(recording_id: str) -> list[dict[str, Any]]:
    """Segments with the current names attached, noise speakers dropped."""
    names = {s["speaker_id"]: s for s in speakers(recording_id)}
    out = []
    for segment in segments(recording_id):
        speaker = names.get(segment["speaker_id"], {"speaker_id": segment["speaker_id"]})
        if speaker.get("resolution") == "noise":
            continue
        item = dict(segment)
        item["display_name"] = display_name(speaker)
        item["decision"] = speaker.get("decision")
        out.append(item)
    return out


def unresolved(recording_id: str) -> list[dict[str, Any]]:
    """Voices the engine could not place: they still need a name."""
    return [
        s
        for s in speakers(recording_id)
        if s["decision"] in ("unknown", "suggested") and not s["resolution"]
    ]


def predicted(recording_id: str) -> list[dict[str, Any]]:
    """Voices the engine named by itself and nobody has checked yet."""
    return [s for s in speakers(recording_id) if s["decision"] == "auto" and not s["resolution"]]


def settled(recording_id: str) -> list[dict[str, Any]]:
    """Named by hand, or a prediction the user confirmed."""
    return [s for s in speakers(recording_id) if s["resolution"] in SETTLED]


def set_aside(recording_id: str) -> list[dict[str, Any]]:
    return [s for s in speakers(recording_id) if s["resolution"] in ("skip", "noise")]


def pending(recording_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
    """Every speaker the engines still cannot name, across every recording.

    These are the rows a re-score can still move. `/label` also includes
    unconfirmed automatic predictions, through `open_for_label()` below.
    """
    where = "" if recording_id is None else " AND s.recording_id = ?"
    args: tuple[Any, ...] = (limit,) if recording_id is None else (recording_id, limit)
    with store.tx(settings().sqlite_path) as conn:
        rows = conn.execute(
            "SELECT s.*, r.filename, r.title, r.engine, r.created_at AS recorded_at"
            " FROM speakers s JOIN recordings r ON r.id = s.recording_id"
            " WHERE s.decision IN ('unknown','suggested')"
            " AND (s.resolution IS NULL OR s.resolution = '')" + where +
            " ORDER BY r.created_at ASC, s.speech_seconds DESC LIMIT ?",
            args,
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["all_scores"] = json.loads(item.get("all_scores") or "[]")
        item["display_title"] = display_title(item)
        item["has_clip"] = (
            clip_for(item["recording_id"], item["speaker_id"], item["clip_path"]) is not None
        )
        out.append(item)
    return out


def open_for_label(recording_id: str | None = None) -> list[dict[str, Any]]:
    """Every voice that still needs a human decision, with no page-size cap.

    A voice is not finished merely because an engine proposed a name. This is
    the complete source for `/label`: unknowns, suggestions and unconfirmed
    automatic predictions, grouped in the UI by recording.
    """
    where = "" if recording_id is None else " AND s.recording_id = ?"
    args: tuple[Any, ...] = () if recording_id is None else (recording_id,)
    with store.tx(settings().sqlite_path) as conn:
        rows = conn.execute(
            "SELECT s.*, r.filename, r.title, r.engine, r.created_at AS recorded_at"
            " FROM speakers s JOIN recordings r ON r.id = s.recording_id"
            " WHERE s.decision IN ('unknown','suggested','auto')"
            " AND (s.resolution IS NULL OR s.resolution = '')" + where +
            " ORDER BY r.created_at ASC, s.speech_seconds DESC",
            args,
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["all_scores"] = json.loads(item.get("all_scores") or "[]")
        item["display_name"] = display_name(item)
        item["display_title"] = display_title(item)
        item["has_clip"] = (
            clip_for(item["recording_id"], item["speaker_id"], item["clip_path"]) is not None
        )
        out.append(item)
    return out


def changed_since(moment: float, limit: int = 60) -> list[dict[str, Any]]:
    """Speakers whose card would look different now than it did at `moment`.

    This is what lets a page keep itself current without redrawing: it asks what
    moved and swaps those cards, so a half-typed name three cards down survives.
    """
    with store.tx(settings().sqlite_path) as conn:
        rows = conn.execute(
            "SELECT s.*, r.filename, r.title, r.engine FROM speakers s"
            " JOIN recordings r ON r.id = s.recording_id"
            " WHERE s.updated_at IS NOT NULL AND s.updated_at > ?"
            " ORDER BY s.updated_at LIMIT ?",
            (moment, limit),
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["all_scores"] = json.loads(item.get("all_scores") or "[]")
        item["display_name"] = display_name(item)
        item["display_title"] = display_title(item)
        item["has_clip"] = (
            clip_for(item["recording_id"], item["speaker_id"], item["clip_path"]) is not None
        )
        out.append(item)
    return out


def still_listed(speaker: dict[str, Any], view: str) -> bool:
    """Does this speaker still belong on that screen at all?"""
    if speaker.get("resolution"):
        return False
    if view == "audit":
        return speaker["decision"] == "auto"
    if view == "label":
        return speaker["decision"] in ("unknown", "suggested", "auto")
    return speaker["decision"] in ("unknown", "suggested", "auto")  # the review page shows both


def named_in(recording_id: str) -> set[str]:
    """Names already given to a speaker in this recording."""
    return {
        str(s["person_name"])
        for s in speakers(recording_id)
        if s["person_name"] and s["resolution"] != "noise"
    }


def all_predictions(limit: int = 500) -> list[dict[str, Any]]:
    """Every unconfirmed prediction in the whole database, least certain first.

    This is what `/audit` shows: the engine's own guesses across every meeting in
    one list, so the ones it was least sure about are the first thing seen.
    """
    with store.tx(settings().sqlite_path) as conn:
        rows = conn.execute(
            "SELECT s.*, r.filename, r.title, r.engine, r.created_at AS recorded_at"
            " FROM speakers s JOIN recordings r ON r.id = s.recording_id"
            " WHERE s.decision = 'auto' AND (s.resolution IS NULL OR s.resolution = '')"
            " ORDER BY COALESCE(s.score, 0) ASC, r.created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["all_scores"] = json.loads(item.get("all_scores") or "[]")
        item["display_name"] = display_name(item)
        item["display_title"] = display_title(item)
        item["has_clip"] = (
            clip_for(item["recording_id"], item["speaker_id"], item["clip_path"]) is not None
        )
        out.append(item)
    return out


def log_tail(recording_id: str, lines: int = 14) -> list[str]:
    path = log_path(recording_id)
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    return [line for line in text.splitlines() if line.strip()][-lines:]


# --------------------------------------------------------------------------- #
# processing
# --------------------------------------------------------------------------- #
def set_status(recording_id: str, status: str, stage: str, error: str | None = None) -> None:
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "UPDATE recordings SET status = ?, stage = ?, error = ?,"
            " started_at = COALESCE(started_at, CASE WHEN ? = 'running' THEN ? END),"
            " finished_at = CASE WHEN ? IN ('done','failed') THEN ? ELSE finished_at END"
            " WHERE id = ?",
            (status, stage, error, status, time.time(), status, time.time(), recording_id),
        )


def set_stage(recording_id: str, stage: str) -> None:
    with store.tx(settings().sqlite_path) as conn:
        conn.execute("UPDATE recordings SET stage = ? WHERE id = ?", (stage, recording_id))


def touch(recording_id: str, owner: str) -> None:
    """"I am still working on this" — see jobs.requeue_orphans."""
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "UPDATE recordings SET owner = ?, heartbeat = ? WHERE id = ?",
            (owner, time.time(), recording_id),
        )


def touch_owned(owner: str) -> int:
    """Keep every recording this server has queued or running marked as alive.

    A queued recording sits in one process's in-memory queue, which no other
    process can see. Without this, a second server would decide the queue had
    been abandoned and run all of it a second time — which is exactly what
    happened the first time this was tried.
    """
    with store.tx(settings().sqlite_path) as conn:
        cursor = conn.execute(
            "UPDATE recordings SET heartbeat = ? WHERE owner = ? AND status IN ('queued','running')",
            (time.time(), owner),
        )
        return cursor.rowcount


def release(recording_id: str) -> None:
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "UPDATE recordings SET owner = NULL, heartbeat = NULL WHERE id = ?", (recording_id,)
        )


def process(recording_id: str, source: Path) -> None:
    """Decode → run the chosen CLI → cut clips → store. Runs on the worker thread."""
    record = get(recording_id)
    if record is None:
        return
    engine, language = record["engine"], record["language"]
    set_status(recording_id, "running", "decoding audio with ffmpeg")
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "UPDATE recordings SET attempts = COALESCE(attempts, 0) + 1 WHERE id = ?",
            (recording_id,),
        )
    # A previous attempt may have been killed part-way through. Everything below
    # rewrites what it touches, but the engine's own result.json is *read* after
    # the run, so a truncated one from last time must not be able to survive a
    # second failure and be parsed as this run's answer.
    (engine_dir(recording_id) / "result.json").unlink(missing_ok=True)

    wav = wav_path(recording_id)
    audio.to_mono16k(source, wav)
    duration = audio.duration_seconds(wav)

    set_stage(recording_id, f"{engine}: diarize, identify and transcribe")
    saved_soniox = directory(recording_id) / "source-soniox.json"
    raw = engines.run_engine(
        engine,
        source,
        engine_dir(recording_id),
        language,
        log_path(recording_id),
        soniox_json=saved_soniox if saved_soniox.is_file() else None,
    )
    run = engines.normalise(engine, raw)
    if run.duration_s <= 0:
        run.duration_s = duration

    set_stage(recording_id, "cutting speaker clips")
    _write_clips(recording_id, run)
    (directory(recording_id) / "normalised.json").write_text(
        json.dumps(
            {
                "id": recording_id,
                "engine": engine,
                "language": language,
                "durationSeconds": run.duration_s,
                "asrEngine": run.asr_engine,
                "speakers": [s.__dict__ for s in run.speakers],
                "segments": [s.__dict__ for s in run.segments],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _persist(recording_id, run)
    set_status(recording_id, "done", f"{len(run.speakers)} speakers, {len(run.segments)} turns")


def _speaker_turns(run: engines.Run, speaker_id: str) -> list[tuple[float, float]]:
    return [(s.start_s, s.end_s) for s in run.segments if s.speaker_id == speaker_id and s.end_s > s.start_s]


def _write_clips(recording_id: str, run: engines.Run) -> None:
    """A review clip and a voice sample for every speaker, cut from our own wav.

    The CLIs only write clips for speakers they could not place; the web app
    wants one for everybody (to play back, and to enrol from later), and wants
    them cut from the same 16 kHz working audio whichever engine ran.

    Our cuts come from the *transcript*, so a speaker the ASR returned no turns
    for gets nothing here even though the diarizer heard them — 9.9 s of speech
    and no clip to play. That speaker is exactly the kind the CLI cut a clip of
    its own for, so adopt it rather than leave the card silent.
    """
    wav = wav_path(recording_id)
    try:
        samples = audio.read_samples(wav)
    except (audio.AudioError, OSError):
        samples = None
    for speaker in run.speakers:
        turns = _speaker_turns(run, speaker.speaker_id)
        clip = clip_path(recording_id, speaker.speaker_id)
        voice = voice_path(recording_id, speaker.speaker_id)
        engine_clip = speaker.clip_path  # what the CLI itself wrote, if anything
        if turns:
            try:
                if audio.write_review_clip(wav, turns, clip, samples) is not None:
                    speaker.clip_path = str(clip)
                spans = audio.enrolment_spans(turns, samples=samples)
                if spans and sum(e - s for s, e in spans) >= audio.MIN_EMBED_S:
                    audio.concat_spans(wav, spans, voice)
                    speaker.voice_path = str(voice)
            except audio.AudioError:
                pass
        if not clip.is_file() and engine_clip and Path(engine_clip).is_file():
            try:
                audio.to_mono16k(Path(engine_clip), clip)
                speaker.clip_path = str(clip)
                # It is all the audio this speaker has, so it is also what an
                # enrolment would have to be made from.
                if not voice.is_file() and audio.duration_seconds(clip) >= audio.MIN_EMBED_S:
                    speaker.voice_path = str(clip)
            except (audio.AudioError, OSError):
                pass
        if speaker.clip_path is None:
            continue
        if not Path(speaker.clip_path).is_file():
            speaker.clip_path = None


def _persist(recording_id: str, run: engines.Run) -> None:
    with store.tx(settings().sqlite_path) as conn:
        conn.execute("DELETE FROM segments WHERE recording_id = ?", (recording_id,))
        conn.execute("DELETE FROM speakers WHERE recording_id = ?", (recording_id,))
        conn.executemany(
            "INSERT INTO segments (recording_id, idx, speaker_id, start_s, end_s, text)"
            " VALUES (?,?,?,?,?,?)",
            [
                (recording_id, i, s.speaker_id, s.start_s, s.end_s, s.text)
                for i, s in enumerate(run.segments)
            ],
        )
        conn.executemany(
            "INSERT INTO speakers (recording_id, speaker_id, decision, person_name, score,"
            " speech_seconds, turn_count, clip_path, voice_path, all_scores, note, same_as)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    recording_id, s.speaker_id, s.decision, s.person_name, s.score,
                    s.speech_seconds, s.turn_count, s.clip_path, s.voice_path,
                    json.dumps(s.all_scores), s.note, s.same_as,
                )
                for s in run.speakers
            ],
        )
        conn.execute(
            "UPDATE recordings SET duration_s = ?, word_count = ?, cost_usd = ?, asr_engine = ?"
            " WHERE id = ?",
            (run.duration_s, run.word_count, run.cost_usd, run.asr_engine, recording_id),
        )


# --------------------------------------------------------------------------- #
# labelling
# --------------------------------------------------------------------------- #
def rebuild_voice(recording_id: str, speaker_id: str) -> Path | None:
    """Cut this speaker's enrolment sample again, this time skipping the silence.

    Recordings processed before the loudness check was added can hold a 60 s
    sample that is almost entirely silence (see `audio.audible_turns`). Rather
    than reprocess the whole meeting, the sample is cut again from the working
    audio and the turns already in the database.
    """
    wav = wav_path(recording_id)
    if not wav.is_file():
        return None
    turns = [
        (float(s["start_s"]), float(s["end_s"]))
        for s in segments(recording_id)
        if s["speaker_id"] == speaker_id and s["end_s"] > s["start_s"]
    ]
    if not turns:
        return None
    try:
        samples = audio.read_samples(wav)
        spans = audio.enrolment_spans(turns, samples=samples)
        if not spans or sum(end - start for start, end in spans) < audio.MIN_EMBED_S:
            return None
        return audio.concat_spans(wav, spans, voice_path(recording_id, speaker_id))
    except (audio.AudioError, OSError):
        return None


def enrolment_source(record: dict[str, Any]) -> str:
    """How an enrolment from this recording is labelled in the people database."""
    return f"{record['filename']} [{record['id'][:8]}]"


def _require_speaker(recording_id: str, speaker_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    record = get(recording_id)
    if record is None:
        raise engines.EngineError(f"no recording {recording_id}")
    speaker = {s["speaker_id"]: s for s in speakers(recording_id)}.get(speaker_id)
    if speaker is None:
        raise engines.EngineError(f"no speaker {speaker_id} in {recording_id}")
    return record, speaker


def teach(record: dict[str, Any], speaker_id: str, name: str) -> dict[str, Any]:
    """Add this speaker's voice to `name` in both databases — exactly once.

    The database already records which (recording, speaker) each sample came
    from, so a second click adds nothing, and a change of mind takes the old
    sample away from whoever it was wrongly filed under before adding the new
    one. Without that, saying a prediction was wrong would leave the wrong
    person holding the voice that taught them to be wrong.
    """
    recording_id = record["id"]
    voice = voice_path(recording_id, speaker_id)
    clip = clip_for(recording_id, speaker_id) or clip_path(recording_id, speaker_id)
    if not voice.is_file():
        voice = clip  # very short speaker: the review clip is all there is
    if not voice.is_file():
        raise engines.EngineError(f"{speaker_id} has no audio to enrol from")
    source = enrolment_source(record)

    with _ENROL_LOCK:
        owner = people_db.sample_owner(source, speaker_id)
        if owner is not None and owner.strip().lower() == name.strip().lower():
            return {"name": name, "local": "already enrolled from this recording",
                    "gemini": "already enrolled from this recording"}
        removed = None
        if owner is not None:
            removed = people_db.remove_sample(source, speaker_id, clip if clip.is_file() else None)
        report = _enrol_or_recut(
            name, record=record, speaker_id=speaker_id, voice=voice, clip=clip, source=source
        )
    if removed is not None:
        report["removed_from"] = owner
    return report


NO_SPEECH = "no speech detected"


def _enrol_or_recut(
    name: str, *, record: dict[str, Any], speaker_id: str, voice: Path, clip: Path, source: str
) -> dict[str, Any]:
    """Enrol, and if the sample turns out to be silence, cut a better one and retry.

    `speakerid enroll` runs its own voice activity detection and refuses audio it
    hears nothing in. That is the right answer to a bad sample and the wrong one
    to give the person clicking ✓ Correct on a speaker who talks for nine
    minutes, so the sample is cut again without the silent turns — and if even
    that is no louder, the review clip (chosen by energy in the first place) is
    used instead. One retry, then the failure is reported in words.
    """
    clip_arg = clip if clip.is_file() else None
    try:
        return people_db.enroll_everywhere(
            name, voice_wav=voice, clip_wav=clip_arg, source=source, cluster_id=speaker_id
        )
    except engines.EngineError as exc:
        if NO_SPEECH not in str(exc).lower():
            raise
    # The re-cut sample first whenever it holds real speech: it is up to 60 s of
    # this voice against the review clip's 10, and more audio makes a better
    # embedding than louder audio does. The clip is the fallback, not the prize.
    recut = rebuild_voice(record["id"], speaker_id)
    second = recut if recut is not None and audio.loudness(recut) >= audio.VOICE_MIN_RMS else None
    if second is None:
        second = clip_arg
    if second is None:
        raise engines.EngineError(
            f"{speaker_id}: the audio kept for this voice has no speech in it, and there is "
            "no clip to fall back on. Skip this one, or name them from another recording."
        )
    try:
        return people_db.enroll_everywhere(
            name, voice_wav=second, clip_wav=clip_arg, source=source, cluster_id=speaker_id
        )
    except engines.EngineError as exc:
        raise engines.EngineError(
            f"{speaker_id}: the audio kept for this voice has no speech in it, even after "
            "cutting it again. Skip this one, or name them from another recording."
        ) from exc


def label(recording_id: str, speaker_id: str, *, name: str) -> dict[str, Any]:
    """Name a speaker: enrol the voice in both databases, then re-match the rest.

    No transcription is re-run — the audio and the turn boundaries are already
    on disk, so this costs nothing even for the paid engines.
    """
    record, _ = _require_speaker(recording_id, speaker_id)
    report = teach(record, speaker_id, name)
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "UPDATE speakers SET decision = 'labeled', person_name = ?, resolution = 'named',"
            " score = 1.0, updated_at = ? WHERE recording_id = ? AND speaker_id = ?",
            (name, time.time(), recording_id, speaker_id),
        )
    # Everywhere, not just here: this voice may be an unknown in five other
    # meetings, and the person should not have to name them one by one.
    rematch(skip=speaker_id)
    return report


# --------------------------------------------------------------------------- #
# the fast path: decide now, enrol in the background
#
# A decision is one row. Its consequences are three subprocesses and a re-score
# of every other unnamed voice, which is seconds. The click waits for the row.
# --------------------------------------------------------------------------- #
def _background_enrol(record: dict[str, Any], speaker_id: str, name: str) -> None:
    try:
        teach(record, speaker_id, name)
        note(record["id"], speaker_id, None)
    except engines.EngineError as exc:
        # The person's decision stands — the transcript says who this is — but the
        # databases did not learn the voice, and the card has to say so.
        note(record["id"], speaker_id, f"not enrolled: {exc}")


def note(recording_id: str, speaker_id: str, text: str | None) -> None:
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "UPDATE speakers SET note = ?, updated_at = ?"
            " WHERE recording_id = ? AND speaker_id = ?",
            (text, time.time(), recording_id, speaker_id),
        )


def rescore_later() -> None:
    """Queue one global re-score, unless one is already waiting to run."""
    tasks.submit(rematch, kind="rescore", coalesce=True)


def label_now(recording_id: str, speaker_id: str, *, name: str) -> dict[str, Any]:
    """Write the name, queue the enrolment and the re-score, return immediately."""
    record, speaker = _require_speaker(recording_id, speaker_id)
    before = {k: speaker.get(k) for k in ("decision", "person_name", "score", "resolution")}
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "UPDATE speakers SET decision = 'labeled', person_name = ?, resolution = 'named',"
            " score = 1.0, note = NULL, updated_at = ? WHERE recording_id = ? AND speaker_id = ?",
            (name, time.time(), recording_id, speaker_id),
        )
    tasks.submit(_background_enrol, record, speaker_id, name, kind="enrol")
    rescore_later()
    return before


def confirm_now(recording_id: str, speaker_id: str) -> dict[str, Any]:
    """"Yes, that is them", recorded now and enrolled in the background."""
    record, speaker = _require_speaker(recording_id, speaker_id)
    name = str(speaker.get("person_name") or "").strip()
    if not name:
        raise engines.EngineError(f"{speaker_id} has no predicted name to confirm")
    before = {k: speaker.get(k) for k in ("decision", "person_name", "score", "resolution")}
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "UPDATE speakers SET resolution = 'confirmed', note = NULL, updated_at = ?"
            " WHERE recording_id = ? AND speaker_id = ?",
            (time.time(), recording_id, speaker_id),
        )
    tasks.submit(_background_enrol, record, speaker_id, name, kind="enrol")
    rescore_later()
    return before


def confirm(recording_id: str, speaker_id: str) -> dict[str, Any]:
    """"Yes, that is them": keep the predicted name, and learn from this recording.

    A prediction costs the database nothing by itself — the engine only matched
    against what was already enrolled. Confirming one is the moment that voice
    is worth keeping, so it is enrolled here and the person gets better at being
    recognised next time.
    """
    record, speaker = _require_speaker(recording_id, speaker_id)
    name = str(speaker.get("person_name") or "").strip()
    if not name:
        raise engines.EngineError(f"{speaker_id} has no predicted name to confirm")
    report = teach(record, speaker_id, name)
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "UPDATE speakers SET resolution = 'confirmed', updated_at = ?"
            " WHERE recording_id = ? AND speaker_id = ?",
            (time.time(), recording_id, speaker_id),
        )
    return report


def resolve(recording_id: str, speaker_id: str, action: str) -> None:
    """`skip` leaves the speaker unnamed; `noise` hides them from the transcript."""
    if action not in ("skip", "noise"):
        raise engines.EngineError(f"unknown action {action!r}")
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "UPDATE speakers SET resolution = ?, updated_at = ?"
            " WHERE recording_id = ? AND speaker_id = ?",
            (action, time.time(), recording_id, speaker_id),
        )


def _match_one(job: tuple[str, str, Path]) -> tuple[str, str, dict[str, Any] | None]:
    recording_id, speaker_id, voice = job
    try:
        return recording_id, speaker_id, engines.match_local(voice)
    except engines.EngineError:
        return recording_id, speaker_id, None


def rematch(recording_id: str | None = None, skip: str | None = None) -> int:
    """Re-score the still-unplaced speakers against the now-larger database.

    Uses `speakerid match`, the same subprocess `soniox/` uses, so the score and
    the auto/suggest decision are the engines' own, not a reimplementation.

    With no `recording_id` this sweeps **every** recording, which is the point of
    naming a voice at all: say once who the quiet woman in the byFounders call is
    and she should stop being an unknown in the other four meetings she attended.
    One `match` costs about half a second, so they run a few at a time; the
    writes are collected and applied together.
    """
    jobs: list[tuple[str, str, Path]] = []
    for speaker in pending(recording_id):
        if speaker["speaker_id"] == skip and recording_id is not None:
            continue
        voice = voice_path(speaker["recording_id"], speaker["speaker_id"])
        if voice.is_file():
            jobs.append((speaker["recording_id"], speaker["speaker_id"], voice))
    if not jobs:
        return 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_match_one, jobs))
    changed = 0
    with store.tx(settings().sqlite_path) as conn:
        for rid, sid, result in results:
            if result is None:
                continue
            conn.execute(
                "UPDATE speakers SET decision = ?, person_name = ?, score = ?, all_scores = ?,"
                " updated_at = ? WHERE recording_id = ? AND speaker_id = ?"
                # Only when something a card shows actually moved: an unchanged
                # re-score must not make the page think the card needs replacing.
                " AND (decision IS NOT ? OR person_name IS NOT ? OR score IS NOT ?)",
                (
                    result.get("decision", "unknown"),
                    result.get("personName"),
                    result.get("score"),
                    json.dumps(result.get("allScores") or []),
                    time.time(),
                    rid,
                    sid,
                    result.get("decision", "unknown"),
                    result.get("personName"),
                    result.get("score"),
                ),
            )
            changed += 1
    return changed
