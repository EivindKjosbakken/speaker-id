"""FastAPI app: three screens, one JSON API, three engines.

Run it with:

    make -C web run          # uv run uvicorn speakerid_web.app:app --port 8008
"""

from __future__ import annotations

import asyncio
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import (
    attendees, audio, engines, jobs, people as people_db, recordings, tasks, transcripts,
)
from . import db as store
from .config import settings

HERE = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(HERE / "templates"))

# One colour per speaker, stable across every screen and reload.
PALETTE = [
    "#2563eb", "#db2777", "#059669", "#d97706", "#7c3aed",
    "#0891b2", "#dc2626", "#65a30d", "#c026d3", "#475569",
]


def colour(speaker_id: str) -> str:
    match = re.search(r"(\d+)", speaker_id or "")
    index = int(match.group(1)) if match else sum(map(ord, speaker_id or "?"))
    return PALETTE[index % len(PALETTE)]


templates.env.filters["colour"] = colour
templates.env.filters["hms"] = transcripts.hms
templates.env.globals["gemini_auto"] = engines.GEMINI_AUTO_CONFIDENCE


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    cfg = settings()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    jobs.data_dirs()
    store.connect(cfg.sqlite_path)
    jobs.requeue_orphans()
    jobs.start()
    yield


app = FastAPI(title="speakerid-web", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(filename: str) -> str:
    cleaned = SAFE.sub("_", Path(filename or "upload").name).strip("._") or "upload"
    return cleaned[:120]


async def save_upload(upload: UploadFile, dest: Path) -> int:
    """Stream to disk in 1 MiB chunks; the write itself goes to a thread so a
    large upload never blocks the event loop."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with dest.open("wb") as fh:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            await asyncio.to_thread(fh.write, chunk)
            size += len(chunk)
    return size


def engine_status() -> list[dict[str, Any]]:
    cfg = settings()
    out = []
    for engine in engines.ENGINES:
        ok, why = cfg.engine_available(engine)
        out.append({"engine": engine, "configured": ok, "detail": why})
    return out


def require_recording(recording_id: str) -> dict[str, Any]:
    record = recordings.get(recording_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"no recording {recording_id}")
    return record


def require_person(person_id: str) -> dict[str, Any]:
    person = people_db.find(person_id)
    if person is None:
        raise HTTPException(status_code=404, detail=f"no person {person_id}")
    return person


# The value the people picker's last option carries. Anything else in the
# drop-down is a name that is already in one of the databases.
ADD_NEW = "__new__"


def picked_name(person: str, name: str) -> str:
    """The name a picker form is asking for: the chosen person, or the typed one."""
    if person.strip() and person.strip() != ADD_NEW:
        return person.strip()
    return name.strip()


PICK_SOMEONE = (
    "Choose a person from the drop-down, or pick “+ Add new speaker…” and type a name."
)


def resolve_name(name: str | None, person_id: str | None) -> str:
    if person_id:
        person = people_db.find(person_id)
        if person is None:
            raise HTTPException(status_code=404, detail=f"no person {person_id}")
        return str(person["name"])
    if name and name.strip():
        return name.strip()
    raise HTTPException(status_code=400, detail="give a name, a person_id or an action")


async def start_recording(
    upload: UploadFile,
    language: str,
    engine: str,
    title: str = "",
    *,
    soniox_json: UploadFile | None = None,
    source_id: str = "",
    source_title: str = "",
    source_url: str = "",
    recorded_at: str = "",
) -> dict[str, Any]:
    if engine not in engines.ENGINES:
        raise HTTPException(status_code=400, detail=f"engine must be one of {engines.ENGINES}")
    if language not in ("en", "no"):
        raise HTTPException(status_code=400, detail="language must be 'en' or 'no'")
    ok, why = settings().engine_available(engine)
    if not ok:
        raise HTTPException(status_code=400, detail=why)
    source_id = source_id.strip()
    if source_id:
        existing = recordings.get_by_source_id(source_id)
        if existing is not None:
            return {"id": existing["id"], "status": existing["status"], "alreadyExists": True}
    if soniox_json is not None and engine != "soniox":
        raise HTTPException(status_code=400, detail="saved Soniox JSON requires engine='soniox'")
    filename = safe_name(upload.filename or "upload")
    recording_id = recordings.create(
        filename,
        engine,
        language,
        title=title.strip()[:200] or None,
        source_id=source_id[:100] or None,
        source_title=source_title.strip()[:500] or None,
        source_url=source_url.strip()[:1000] or None,
        recorded_at=recorded_at.strip()[:100] or None,
    )
    dest = recordings.directory(recording_id) / f"original{Path(filename).suffix or '.bin'}"
    size = await save_upload(upload, dest)
    if size == 0:
        recordings.set_status(recording_id, "failed", "failed", "the uploaded file was empty")
        raise HTTPException(status_code=400, detail="the uploaded file was empty")
    if soniox_json is not None:
        saved_json = recordings.directory(recording_id) / "source-soniox.json"
        json_size = await save_upload(soniox_json, saved_json)
        if json_size == 0:
            recordings.set_status(recording_id, "failed", "failed", "the saved Soniox JSON was empty")
            raise HTTPException(status_code=400, detail="the saved Soniox JSON was empty")
    ahead = jobs.submit(recording_id, dest)
    if ahead:
        recordings.set_stage(recording_id, f"queued — {ahead} recording(s) ahead")
    return {"id": recording_id, "filename": filename, "title": title.strip() or None,
            "engine": engine, "language": language,
            "bytes": size, "queuedBehind": ahead, "status": "queued"}


# --------------------------------------------------------------------------- #
# screens
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> Response:
    return templates.TemplateResponse(
        request,
        "index.html",
        {"engines": engine_status(), "recordings": recordings.listing(), "queue": jobs.depth()},
    )


@app.get("/meetings", response_class=HTMLResponse)
async def meetings_page(request: Request) -> Response:
    meetings = recordings.meeting_library()
    unknown_people = set().union(
        *(meeting["unknown_identity_keys"] for meeting in meetings)
    )
    return templates.TemplateResponse(
        request,
        "meetings.html",
        {
            "meetings": meetings,
            "ready": sum(1 for meeting in meetings if meeting["status"] == "done"),
            "unavailable": sum(1 for meeting in meetings if meeting["status"] != "done"),
            "unknown": len(unknown_people),
        },
    )


@app.get("/meetings/{recording_id}", response_class=HTMLResponse)
async def meeting_page(request: Request, recording_id: str) -> Response:
    meeting = recordings.meeting_summary(recording_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail=f"no meeting {recording_id}")
    return templates.TemplateResponse(
        request,
        "meeting.html",
        {
            "meeting": meeting,
            "speakers": recordings.speakers(recording_id),
            "segments": recordings.transcript(recording_id),
        },
    )


@app.post("/upload")
async def upload_form(
    request: Request,
    file: UploadFile,
    language: str = Form("en"),
    engine: str = Form("local"),
    title: str = Form(""),
) -> Response:
    created = await start_recording(file, language, engine, title)
    return RedirectResponse(f"/r/{created['id']}", status_code=303)


@app.get("/partials/recordings", response_class=HTMLResponse)
async def partial_recordings(request: Request) -> Response:
    return templates.TemplateResponse(
        request, "_recordings.html", {"recordings": recordings.listing()}
    )


@app.get("/r/{recording_id}", response_class=HTMLResponse)
async def recording_page(request: Request, recording_id: str) -> Response:
    record = require_recording(recording_id)
    return templates.TemplateResponse(request, "recording.html", {"record": record})


def panel_fragment(request: Request, recording_id: str, error: str | None = None) -> Response:
    """The status panel, or the transcript once the run has ended."""
    record = require_recording(recording_id)
    if record["status"] in recordings.TERMINAL:
        return templates.TemplateResponse(
            request,
            "_transcript.html",
            {
                "record": record,
                "speakers": recordings.speakers(recording_id),
                "segments": recordings.transcript(recording_id),
                "people": people_db.everyone(),
                "unresolved": recordings.unresolved(recording_id),
                "to_confirm": recordings.predicted(recording_id),
                "error": error,
            },
        )
    started = record["started_at"] or record["created_at"]
    return templates.TemplateResponse(
        request,
        "_status.html",
        {
            "record": record,
            "log": recordings.log_tail(recording_id),
            "elapsed": max(0.0, time.time() - float(started)),
        },
    )


@app.get("/r/{recording_id}/panel", response_class=HTMLResponse)
async def recording_panel(request: Request, recording_id: str) -> Response:
    """Polled every 2 s while the engine runs; becomes the transcript when done."""
    return panel_fragment(request, recording_id)


def review_context(recording_id: str, error: str | None = None) -> dict[str, Any]:
    record = require_recording(recording_id)
    return {
        "record": record,
        "cards": recordings.unresolved(recording_id),
        "predicted": recordings.predicted(recording_id),
        "resolved": recordings.settled(recording_id),
        "aside": recordings.set_aside(recording_id),
        "people": people_db.everyone(),
        "pending": tasks.pending(),
        "now": time.time(),
        "since": time.time(),
        "error": error,
    }


@app.get("/r/{recording_id}/review", response_class=HTMLResponse)
async def review_page(request: Request, recording_id: str) -> Response:
    return templates.TemplateResponse(request, "review.html", review_context(recording_id))


def review_fragment(request: Request, recording_id: str, error: str | None = None) -> Response:
    return templates.TemplateResponse(
        request, "_review_list.html", review_context(recording_id, error)
    )


@app.get("/partials/review/{recording_id}", response_class=HTMLResponse)
async def partial_review(request: Request, recording_id: str) -> Response:
    return review_fragment(request, recording_id)


def label_context(error: str | None = None) -> dict[str, Any]:
    """Every voice awaiting a human decision, grouped by meeting.

    Unknowns and unconfirmed predictions share one page, oldest meeting first:
    the complete queue to work through, not a tour of recordings or screens.
    """
    groups: list[dict[str, Any]] = []
    by_recording: dict[str, dict[str, Any]] = {}
    voices = recordings.open_for_label()
    for speaker in voices:
        group = by_recording.get(speaker["recording_id"])
        if group is None:
            group = {
                "id": speaker["recording_id"],
                "title": speaker["display_title"],
                "filename": speaker["filename"],
                "engine": speaker["engine"],
                "recorded_at": speaker["recorded_at"],
                "meeting": attendees.meeting(
                    speaker["recording_id"], recordings.named_in(speaker["recording_id"])
                ),
                "cards": [],
            }
            by_recording[speaker["recording_id"]] = group
            groups.append(group)
        group["cards"].append(speaker)
    groups.sort(key=lambda g: (
        attendees.when(g["id"]) is None,
        str(attendees.when(g["id"]) or ""),
        g["recorded_at"],
    ))
    for group in groups:
        moment = attendees.when(group["id"])
        if moment is not None:
            group["when"] = moment.strftime("%a %-d %b, %H:%M")
        else:
            group["when"] = (
                datetime.fromtimestamp(float(group["recorded_at"])).strftime("%a %-d %b")
                + " (uploaded)"
            )
    return {
        "groups": groups,
        "count": len(voices),
        "unknown_count": sum(s["decision"] != "auto" for s in voices),
        "prediction_count": sum(s["decision"] == "auto" for s in voices),
        "people": people_db.everyone(),
        "pending": tasks.pending(),
        "now": time.time(),
        "since": time.time(),
        "error": error,
    }


@app.get("/label", response_class=HTMLResponse)
async def label_page(request: Request) -> Response:
    return templates.TemplateResponse(request, "label.html", label_context())


def label_fragment(request: Request, error: str | None = None) -> Response:
    return templates.TemplateResponse(request, "_label_list.html", label_context(error))


@app.get("/partials/label", response_class=HTMLResponse)
async def partial_label(request: Request) -> Response:
    return label_fragment(request)


@app.post("/ui/label/recheck", response_class=HTMLResponse)
async def ui_label_recheck(request: Request) -> Response:
    """Re-score every unnamed voice against the database as it stands now.

    Queued, not awaited: it is one `speakerid match` per unnamed voice. The strip
    says it is running and reloads the list when it ends.
    """
    recordings.rescore_later()
    return label_fragment(request)


@app.get("/audit", response_class=HTMLResponse)
async def audit_page(request: Request) -> Response:
    return templates.TemplateResponse(request, "audit.html", audit_context())


def audit_context(error: str | None = None) -> dict[str, Any]:
    return {
        "rows": recordings.all_predictions(),
        "people": people_db.everyone(),
        "pending": tasks.pending(),
        "now": time.time(),
        "since": time.time(),
        "error": error,
    }


def audit_fragment(request: Request, error: str | None = None) -> Response:
    return templates.TemplateResponse(request, "_audit_list.html", audit_context(error))


@app.get("/partials/audit", response_class=HTMLResponse)
async def partial_audit(request: Request) -> Response:
    return audit_fragment(request)


@app.get("/people", response_class=HTMLResponse)
async def people_page(request: Request) -> Response:
    return templates.TemplateResponse(
        request, "people.html", {"people": people_db.everyone(), "db": settings()}
    )


def people_fragment(request: Request, error: str | None = None) -> Response:
    return templates.TemplateResponse(
        request, "_people_list.html", {"people": people_db.everyone(), "error": error}
    )


@app.get("/partials/people", response_class=HTMLResponse)
async def partial_people(request: Request) -> Response:
    return people_fragment(request)


# --------------------------------------------------------------------------- #
# htmx actions (HTML in, HTML out)
#
# These always answer 200 with the re-rendered fragment, with any failure as an
# `error` inside it. htmx does not swap a 4xx response, so an error returned
# with its "correct" status code is simply never shown: the user clicks Save
# and the page sits there. The status codes live on the JSON API instead.
# --------------------------------------------------------------------------- #
@app.post("/ui/r/{recording_id}/speakers/{speaker_id}/label", response_class=HTMLResponse)
async def ui_label(
    request: Request,
    recording_id: str,
    speaker_id: str,
    name: str = Form(""),
    person: str = Form(""),
    action: str = Form(""),
    back: str = Form("transcript"),
) -> Response:
    """Answer in milliseconds: write the decision, hand the slow part to `tasks`.

    Enrolling a voice is three subprocesses and re-scoring the others is one per
    unnamed voice in the database. None of that has to happen before the card can
    say "Saved" — the decision itself is a single row.
    """
    require_recording(recording_id)
    error: str | None = None
    heading = detail = ""
    try:
        if action in ("skip", "noise"):
            recordings.resolve(recording_id, speaker_id, action)
            heading = "Skipped" if action == "skip" else "Marked as noise"
        elif action == "confirm":
            recordings.confirm_now(recording_id, speaker_id)
            speaker = recordings.speaker(recording_id, speaker_id) or {}
            heading = f"Confirmed — {speaker.get('person_name') or speaker_id}"
            detail = "learning this voice in the background"
        else:
            chosen = picked_name(person, name)
            if not chosen:
                error = PICK_SOMEONE
            else:
                recordings.label_now(recording_id, speaker_id, name=chosen)
                heading = f"Saved — {chosen}"
                detail = "learning this voice in the background"
    except engines.EngineError as exc:
        error = str(exc)

    if back == "transcript":
        # The transcript is one page of names; it is cheap and it has to redraw.
        return panel_fragment(request, recording_id, error)
    if error:
        return card_fragment(request, recording_id, speaker_id, back, error)
    return templates.TemplateResponse(
        request,
        "_saved_card.html",
        {
            "recording_id": recording_id,
            "speaker_id": speaker_id,
            "heading": heading,
            "detail": detail,
            "back": back,
            **work_status(back, recording_id, oob=True),
        },
    )


def work_status(
    back: str,
    recording_id: str | None = None,
    *,
    oob: bool = False,
    polling: bool = False,
    since: float | None = None,
) -> dict[str, Any]:
    """The strip, plus the cards that moved since the page last looked.

    Nothing here ever replaces a list. The page asks what changed, and only
    those cards are swapped — which is the difference between a page that keeps
    itself current and one that wipes the name you were halfway through typing.
    """
    now = time.time()
    updates: list[dict[str, Any]] = []
    if since is not None:
        for speaker in recordings.changed_since(since):
            listed = recordings.still_listed(speaker, back)
            updates.append(
                {
                    "speaker": speaker,
                    "listed": listed,
                    "back": back,
                    "where": speaker.get("display_title"),
                    "meeting": attendees.meeting(
                        speaker["recording_id"], recordings.named_in(speaker["recording_id"])
                    ) if listed and back == "label" else None,
                }
            )
    return {
        "pending": tasks.pending(),
        "oob": oob,
        "polling": polling,
        "refresh": back,
        "refresh_id": recording_id,
        "since": since if since is not None else now,
        "now": now,
        "updates": updates,
        "people": people_db.everyone() if updates else [],
    }


@app.get("/partials/work", response_class=HTMLResponse)
async def partial_work(
    request: Request, refresh: str = "label", id: str | None = None, since: float | None = None
) -> Response:
    """Polled while background work runs. Updates the strip and the moved cards only."""
    return templates.TemplateResponse(
        request, "_work_status.html", work_status(refresh, id, polling=True, since=since)
    )


@app.get("/partials/card/{recording_id}/{speaker_id}", response_class=HTMLResponse)
async def partial_card(
    request: Request, recording_id: str, speaker_id: str, back: str = "label"
) -> Response:
    """One card, editable again — what "Change" on a saved card asks for."""
    return card_fragment(request, recording_id, speaker_id, back)


def card_fragment(
    request: Request, recording_id: str, speaker_id: str, back: str, error: str | None = None
) -> Response:
    speaker = recordings.speaker(recording_id, speaker_id)
    if speaker is None:
        raise HTTPException(status_code=404, detail=f"no speaker {speaker_id} in {recording_id}")
    record = require_recording(recording_id)
    return templates.TemplateResponse(
        request,
        "_card.html",
        {
            "s": speaker,
            "people": people_db.everyone(),
            "back": back,
            "where": record["display_title"],
            "meeting": attendees.meeting(recording_id, recordings.named_in(recording_id)),
            "error": error,
        },
    )


@app.post("/ui/people/{person_id}/rename", response_class=HTMLResponse)
async def ui_rename(request: Request, person_id: str, name: str = Form("")) -> Response:
    error = None
    if not name.strip():
        error = "A person needs a name."
    else:
        try:
            await asyncio.to_thread(people_db.rename, person_id, name.strip())
        except engines.EngineError as exc:
            error = str(exc)
    return people_fragment(request, error)


@app.post("/ui/people/{person_id}/merge", response_class=HTMLResponse)
async def ui_merge(request: Request, person_id: str, target: str = Form("")) -> Response:
    error = None
    if not target.strip():
        # the drop-down's own first option — say so rather than answering with
        # an unchanged page that looks like nothing happened
        error = "Choose who to merge this person into."
    else:
        try:
            await asyncio.to_thread(people_db.merge, person_id, target)
        except engines.EngineError as exc:
            error = str(exc)
    return people_fragment(request, error)


@app.post("/ui/people/{person_id}/delete", response_class=HTMLResponse)
async def ui_delete(request: Request, person_id: str) -> Response:
    error = None
    try:
        await asyncio.to_thread(people_db.delete, person_id)
    except engines.EngineError as exc:
        error = str(exc)
    return people_fragment(request, error)


# --------------------------------------------------------------------------- #
# JSON API
# --------------------------------------------------------------------------- #
@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    cfg = settings()
    return {
        "ok": True,
        "queueDepth": jobs.depth(),
        "db": str(cfg.db_dir),
        "geminiDb": str(cfg.gemini_db_dir),
        "data": str(cfg.data_dir),
        "engines": {e["engine"]: e["configured"] for e in engine_status()},
    }


@app.get("/api/engines")
async def api_engines() -> list[dict[str, Any]]:
    return engine_status()


@app.post("/api/recordings", status_code=202)
async def api_create_recording(
    file: UploadFile,
    language: str = Form("en"),
    engine: str = Form("local"),
    title: str = Form(""),
    soniox_json: UploadFile | None = None,
    source_id: str = Form(""),
    source_title: str = Form(""),
    source_url: str = Form(""),
    recorded_at: str = Form(""),
) -> dict[str, Any]:
    """`title` is optional: what to call this meeting instead of the file's name."""
    return await start_recording(
        file,
        language,
        engine,
        title,
        soniox_json=soniox_json,
        source_id=source_id,
        source_title=source_title,
        source_url=source_url,
        recorded_at=recorded_at,
    )


@app.get("/api/recordings")
async def api_recordings(limit: int = 50) -> list[dict[str, Any]]:
    return recordings.listing(limit)


@app.get("/api/recordings/{recording_id}")
async def api_recording(recording_id: str) -> dict[str, Any]:
    record = require_recording(recording_id)
    record["log"] = recordings.log_tail(recording_id)
    record["speakers"] = recordings.speakers(recording_id)
    return record


@app.get("/api/recordings/{recording_id}/speakers")
async def api_speakers(recording_id: str) -> list[dict[str, Any]]:
    require_recording(recording_id)
    return recordings.speakers(recording_id)


@app.get("/api/recordings/{recording_id}/clip/{speaker_id}.wav")
async def api_clip(recording_id: str, speaker_id: str) -> Response:
    require_recording(recording_id)
    path = recordings.clip_for(recording_id, speaker_id)
    if path is None:
        raise HTTPException(status_code=404, detail=f"no clip for {speaker_id}")
    return FileResponse(path, media_type="audio/wav", filename=f"{speaker_id}.wav")


@app.get("/api/recordings/{recording_id}/audio.wav")
async def api_audio(recording_id: str) -> Response:
    """The whole recording (16 kHz mono) for the transcript player; Range-capable."""
    require_recording(recording_id)
    path = recordings.wav_path(recording_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="no audio for this recording")
    return FileResponse(path, media_type="audio/wav")


@app.get("/api/recordings/{recording_id}/voice/{speaker_id}.wav")
async def api_voice(recording_id: str, speaker_id: str) -> Response:
    require_recording(recording_id)
    path = recordings.voice_path(recording_id, speaker_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"no voice sample for {speaker_id}")
    return FileResponse(path, media_type="audio/wav", filename=f"{speaker_id}-voice.wav")


@app.post("/api/recordings/{recording_id}/speakers/{speaker_id}/label")
async def api_label(recording_id: str, speaker_id: str, body: dict[str, Any]) -> dict[str, Any]:
    require_recording(recording_id)
    action = str(body.get("action") or "").strip()
    try:
        if action == "confirm":
            report = await asyncio.to_thread(recordings.confirm, recording_id, speaker_id)
            return {"ok": True, "speaker": speaker_id, "action": action, "enrolled": report,
                    "speakers": recordings.speakers(recording_id)}
        if action:
            await asyncio.to_thread(recordings.resolve, recording_id, speaker_id, action)
            return {"ok": True, "speaker": speaker_id, "action": action}
        name = resolve_name(body.get("name"), body.get("person_id"))
        report = await asyncio.to_thread(recordings.label, recording_id, speaker_id, name=name)
    except engines.EngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "speaker": speaker_id, "enrolled": report,
            "speakers": recordings.speakers(recording_id)}


@app.get("/api/recordings/{recording_id}/transcript")
async def api_transcript(recording_id: str, format: str = "md") -> Response:
    record = require_recording(recording_id)
    if record["status"] != "done":
        raise HTTPException(status_code=409, detail=f"recording is {record['status']}")
    try:
        body, media_type = transcripts.render(recording_id, format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    stem = Path(record["filename"]).stem
    return Response(
        body,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{stem}.{format}"'},
    )


@app.get("/api/people")
async def api_people() -> list[dict[str, Any]]:
    return people_db.everyone()


@app.post("/api/people", status_code=201)
async def api_people_add(
    file: UploadFile, name: str = Form(...)
) -> dict[str, Any]:
    """Enrol a person straight from a clip, into both databases."""
    cfg = settings()
    tmp = cfg.data_dir / "uploads" / f"{people_db.slugify(name)}-{Path(safe_name(file.filename or 'clip')).stem}.src"
    await save_upload(file, tmp)
    wav = tmp.with_suffix(".wav")
    try:
        await asyncio.to_thread(audio.to_mono16k, tmp, wav)
        seconds = audio.duration_seconds(wav)
        clip = wav
        if seconds > audio.REVIEW_CLIP_MAX_S:
            clip = wav.with_name(wav.stem + "-clip.wav")
            await asyncio.to_thread(
                audio.to_mono16k, wav, clip, start_s=0.0, duration_s=audio.REVIEW_CLIP_MAX_S
            )
        report = await asyncio.to_thread(
            people_db.enroll_everywhere,
            name.strip(),
            voice_wav=wav,
            clip_wav=clip,
            source=safe_name(file.filename or "clip"),
            cluster_id="upload",
        )
    except (audio.AudioError, engines.EngineError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp.unlink(missing_ok=True)
    return {"ok": True, "name": name.strip(), "enrolled": report}


@app.get("/api/people/{person_id}")
async def api_person(person_id: str) -> dict[str, Any]:
    return require_person(person_id)


@app.patch("/api/people/{person_id}")
async def api_person_rename(person_id: str, body: dict[str, Any]) -> dict[str, Any]:
    require_person(person_id)
    name = str(body.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="name is required")
    try:
        result = await asyncio.to_thread(people_db.rename, person_id, name)
    except engines.EngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "renamed": result}


@app.delete("/api/people/{person_id}")
async def api_person_delete(person_id: str) -> dict[str, Any]:
    require_person(person_id)
    try:
        result = await asyncio.to_thread(people_db.delete, person_id)
    except engines.EngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "deleted": result}


@app.post("/api/people/{person_id}/merge")
async def api_person_merge(person_id: str, body: dict[str, Any]) -> dict[str, Any]:
    require_person(person_id)
    target = str(body.get("target") or body.get("into") or "").strip()
    if not target:
        raise HTTPException(status_code=400, detail="target is required")
    require_person(target)
    try:
        result = await asyncio.to_thread(people_db.merge, person_id, target)
    except engines.EngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "merged": result}


@app.get("/api/people/{person_id}/samples/{kind}/{index}.wav")
async def api_person_sample(person_id: str, kind: str, index: int) -> Response:
    person = require_person(person_id)
    if kind == "gemini":
        samples = person["gemini_samples"]
        if index >= len(samples):
            raise HTTPException(status_code=404, detail="no such sample")
        path = settings().gemini_db_dir / str(samples[index]["file"])
    elif kind == "local":
        samples = person["local_samples"]
        if index >= len(samples):
            raise HTTPException(status_code=404, detail="no such sample")
        found = people_db.local_sample_path(
            samples[index].get("source") or "", samples[index].get("cluster_id") or ""
        )
        if found is None:
            raise HTTPException(
                status_code=404,
                detail="the local database stores embeddings only; no audio was kept for this sample",
            )
        path = found
    else:
        raise HTTPException(status_code=400, detail="kind must be local or gemini")
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"missing sample file {path.name}")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@app.exception_handler(engines.EngineError)
async def engine_error_handler(request: Request, exc: engines.EngineError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=400)
