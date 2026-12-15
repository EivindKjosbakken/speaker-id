"""A one-at-a-time background worker.

Diarization, ASR and the CoreML models all want the machine to themselves, and
the paid engines are billed per run, so recordings are processed strictly one
after another. Uploads never wait: the HTTP handler streams the file to disk,
puts the id on this queue and returns immediately.

A run says it is alive. `recordings.owner`/`heartbeat` are stamped while a
recording is being processed, which is what makes restarting the server safe in
the middle of a hundred-file import: on start-up anything whose heartbeat has
gone cold is **re-queued and run again**, not marked failed, and anything with a
live heartbeat belongs to another server process and is left alone.
"""

from __future__ import annotations

import os
import queue
import socket
import threading
import time
import traceback
from pathlib import Path

from . import recordings
from .config import settings

# A recording whose heartbeat is older than this has no live worker behind it.
STALE_AFTER_S = 90.0
HEARTBEAT_EVERY_S = 15.0
MAX_ATTEMPTS = 3

_queue: "queue.Queue[tuple[str, Path]]" = queue.Queue()
_worker: threading.Thread | None = None
_beat: threading.Thread | None = None
_lock = threading.Lock()
_busy = threading.Event()  # a recording is out of the queue and being processed


def instance() -> str:
    """Who this process is, in the heartbeat column."""
    return f"{socket.gethostname()}:{os.getpid()}"


def _loop() -> None:
    while True:
        recording_id, source = _queue.get()
        _busy.set()
        recordings.touch(recording_id, instance())
        try:
            recordings.process(recording_id, source)
        except Exception as exc:  # noqa: BLE001 - the failure belongs in the UI
            detail = f"{exc}"
            try:
                recordings.log_path(recording_id).parent.mkdir(parents=True, exist_ok=True)
                with recordings.log_path(recording_id).open("a", encoding="utf-8") as fh:
                    fh.write("\n" + traceback.format_exc())
            except OSError:
                pass
            recordings.set_status(recording_id, "failed", "failed", detail[:2000])
        finally:
            recordings.release(recording_id)
            _busy.clear()
            _queue.task_done()


def _heartbeat_loop() -> None:
    """Say, for everything this process has queued or running, that it is alive."""
    while True:
        time.sleep(HEARTBEAT_EVERY_S)
        try:
            recordings.touch_owned(instance())
        except Exception:  # noqa: BLE001 - a missed beat is not worth dying over
            pass


def start() -> None:
    global _worker, _beat
    if not settings().worker:
        return
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_loop, name="speakerid-worker", daemon=True)
            _worker.start()
        if _beat is None or not _beat.is_alive():
            _beat = threading.Thread(
                target=_heartbeat_loop, name="speakerid-heartbeat", daemon=True
            )
            _beat.start()


def submit(recording_id: str, source: Path) -> int:
    """Queue a recording and return how many jobs are ahead of it.

    The one already out of the queue and running counts: it is what the new
    recording is actually waiting for. The row is claimed as this process's
    before it goes on the queue, so no other server treats it as abandoned.
    """
    if not settings().worker:
        # A second server, started to look at the data, must never run anybody
        # else's queue. The recording stays queued for the server that processes.
        return _queue.qsize()
    start()
    recordings.touch(recording_id, instance())
    ahead = _queue.qsize() + (1 if _busy.is_set() else 0)
    _queue.put((recording_id, source))
    return ahead


def source_for(recording_id: str) -> Path | None:
    """The uploaded bytes, whatever extension they arrived with."""
    directory = recordings.directory(recording_id)
    found = sorted(directory.glob("original.*"))
    return found[0] if found else None


def requeue_orphans() -> int:
    """Run again whatever a previous server process was in the middle of.

    Restarting used to mark those recordings `failed`, which is a lie the moment
    the restart is ours: nothing about them failed, they were interrupted. They
    go back on the queue instead, with their attempt counted, and only a
    recording that has already been tried `MAX_ATTEMPTS` times — or whose
    uploaded file is gone — is failed for real.

    A recording another *live* server is working on is left alone; its heartbeat
    is fresh.
    """
    if not settings().worker:
        return 0
    requeued = 0
    for record in recordings.listing(limit=1000):
        if record["status"] not in ("queued", "running"):
            continue
        beat = record.get("heartbeat")
        if beat and (time.time() - float(beat)) < STALE_AFTER_S:
            continue  # someone else is on it
        source = source_for(record["id"])
        attempts = int(record.get("attempts") or 0)
        if source is None:
            recordings.set_status(
                record["id"], "failed", "failed", "the uploaded file is no longer on disk"
            )
            continue
        if attempts >= MAX_ATTEMPTS:
            recordings.set_status(
                record["id"], "failed", "failed",
                f"gave up after {attempts} attempts — see the log for what the engine said",
            )
            continue
        recordings.set_status(record["id"], "queued", "re-queued after a server restart")
        submit(record["id"], source)
        requeued += 1
    return requeued


def depth() -> int:
    return _queue.qsize()


def busy() -> bool:
    return _busy.is_set()


def data_dirs() -> None:
    cfg = settings()
    cfg.recordings_dir.mkdir(parents=True, exist_ok=True)
    cfg.voice_samples_dir.mkdir(parents=True, exist_ok=True)
