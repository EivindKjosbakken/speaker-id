"""The work a click should not wait for.

Naming a voice is two decisions and three subprocesses. The decision — this
speaker is Deina — is a single row in SQLite and takes under a millisecond. The
consequences are slow: `speakerid enroll` and `speakerid-gemini people add` are
a second or two each, and re-scoring every other unnamed voice in the database
is one `speakerid match` per voice. Doing all of that inside the POST made Save
feel broken.

So the POST writes the decision and returns, and everything else happens here,
on one background thread. One thread, not a pool, because these are the same
CLIs the labelling path uses and they must not race each other over the two
`people.json` files — and because FIFO order is what makes undo well defined:
whatever was queued before it has already run.

`rescore` is coalesced. Ten saves in a row queue at most two sweeps: the one
running and the one waiting, since a third would compute exactly what the second
one is about to.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from typing import Any, Callable

_queue: "queue.Queue[tuple[str, Callable[..., Any], tuple[Any, ...]]]" = queue.Queue()
_worker: threading.Thread | None = None
_lock = threading.Lock()

_running: str | None = None  # what the thread is doing right now, for the UI
_queued_kinds: set[str] = set()  # coalescing keys waiting in the queue
_finished_at = 0.0
_last_error: str | None = None


def _loop() -> None:
    global _running, _finished_at, _last_error
    while True:
        kind, fn, args = _queue.get()
        with _lock:
            _queued_kinds.discard(kind)
            _running = kind
        try:
            fn(*args)
            _last_error = None
        except Exception as exc:  # noqa: BLE001 - a background failure must not kill the thread
            _last_error = f"{kind}: {exc}"
            traceback.print_exc()
        finally:
            with _lock:
                _running = None
                _finished_at = time.time()
            _queue.task_done()


def start() -> None:
    global _worker
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_loop, name="speakerid-tasks", daemon=True)
            _worker.start()


def submit(fn: Callable[..., Any], *args: Any, kind: str = "work", coalesce: bool = False) -> None:
    """Queue background work. `coalesce` drops it if one of the same kind waits."""
    start()
    with _lock:
        if coalesce and kind in _queued_kinds:
            return
        _queued_kinds.add(kind)
    _queue.put((kind, fn, args))


def pending() -> int:
    """How many pieces of work are outstanding, the running one included."""
    with _lock:
        return _queue.unfinished_tasks


def running() -> str | None:
    with _lock:
        return _running


def finished_within(seconds: float) -> bool:
    return bool(_finished_at) and (time.time() - _finished_at) <= seconds


def last_error() -> str | None:
    return _last_error


def drain(timeout: float = 60.0) -> bool:
    """Wait for the queue to empty — for tests and for a clean shutdown."""
    deadline = time.time() + timeout
    while pending() and time.time() < deadline:
        time.sleep(0.05)
    return pending() == 0
