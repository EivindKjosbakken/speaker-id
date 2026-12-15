"""The app's own SQLite store: recordings, their segments and their speakers.

Person *identity* deliberately does not live here — it lives in the engines'
databases (`~/.speakerid/people.json` for local+soniox, `~/.speakerid/people/`
for gemini). This file only remembers what the web app itself did: which file
was uploaded, what the engine returned, and which speaker the user renamed.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_local = threading.local()

SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
    id            TEXT PRIMARY KEY,
    filename      TEXT NOT NULL,
    title         TEXT,                   -- what the uploader called it; falls back to filename
    engine        TEXT NOT NULL,
    language      TEXT NOT NULL,
    status        TEXT NOT NULL,          -- queued | running | done | failed
    stage         TEXT NOT NULL DEFAULT '',
    error         TEXT,
    created_at    REAL NOT NULL,
    started_at    REAL,
    finished_at   REAL,
    duration_s    REAL,
    word_count    INTEGER,
    cost_usd      REAL,
    asr_engine    TEXT
    ,source_id     TEXT
    ,source_title  TEXT
    ,source_url    TEXT
    ,recorded_at   TEXT
);

CREATE TABLE IF NOT EXISTS segments (
    recording_id  TEXT NOT NULL,
    idx           INTEGER NOT NULL,
    speaker_id    TEXT NOT NULL,
    start_s       REAL NOT NULL,
    end_s         REAL NOT NULL,
    text          TEXT NOT NULL,
    PRIMARY KEY (recording_id, idx)
);

CREATE TABLE IF NOT EXISTS speakers (
    recording_id    TEXT NOT NULL,
    speaker_id      TEXT NOT NULL,
    decision        TEXT NOT NULL,        -- auto | suggested | unknown | labeled
    person_name     TEXT,
    score           REAL,
    speech_seconds  REAL NOT NULL DEFAULT 0,
    turn_count      INTEGER NOT NULL DEFAULT 0,
    clip_path       TEXT,
    voice_path      TEXT,
    all_scores      TEXT,                 -- JSON list
    note            TEXT,
    resolution      TEXT,                 -- NULL | named | confirmed | skip | noise
    same_as         TEXT,                 -- other speaker_id this voice resembles
    PRIMARY KEY (recording_id, speaker_id)
);

-- Where the audio behind a local-DB enrolment sample lives, so /people can play
-- it back: the local Swift DB stores embeddings only, never audio.
CREATE TABLE IF NOT EXISTS local_sample_audio (
    source      TEXT NOT NULL,            -- the --source we passed to `speakerid enroll`
    cluster_id  TEXT NOT NULL,            -- the --cluster-id we passed
    person_name TEXT NOT NULL,
    path        TEXT NOT NULL,
    created_at  REAL NOT NULL,
    PRIMARY KEY (source, cluster_id)
);
"""

# Columns added after a database already existed somewhere. `CREATE TABLE IF NOT
# EXISTS` above never touches a table that is already there, so the schema of an
# older file has to be brought forward by hand. Every one of these is nullable,
# so an older row stays valid exactly as it is.
ADDED_COLUMNS: dict[str, dict[str, str]] = {
    "recordings": {
        "title": "TEXT",
        "attempts": "INTEGER NOT NULL DEFAULT 0",  # how many times we have run it
        "owner": "TEXT",  # which server process is processing it
        "heartbeat": "REAL",  # ... and when that process last said so
        "source_id": "TEXT",  # stable Notion page id for archive imports
        "source_title": "TEXT",  # original Notion title used by downstream copies
        "source_url": "TEXT",  # source page retained as provenance
        "recorded_at": "TEXT",  # source recording time, not upload time
    },
    # When this speaker last changed, so a page can ask for just the cards that
    # moved instead of redrawing itself.
    "speakers": {"updated_at": "REAL"},
}


def migrate(conn: sqlite3.Connection) -> None:
    for table, columns in ADDED_COLUMNS.items():
        have = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, decl in columns.items():
            if name not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS recordings_source_id_unique "
        "ON recordings(source_id) WHERE source_id IS NOT NULL AND source_id <> ''"
    )
    # A historical bulk action could stamp `named` without a person_name. Such
    # a row disappeared from /label while the transcript still showed the raw
    # speaker id. It is unresolved, so put it back in the queue.
    conn.execute(
        "UPDATE speakers SET resolution = NULL "
        "WHERE resolution = 'named' AND (person_name IS NULL OR trim(person_name) = '')"
    )
    conn.commit()


def connect(path: Path) -> sqlite3.Connection:
    """One connection per thread; SQLite objects are not shareable across them."""
    conn: sqlite3.Connection | None = getattr(_local, "conn", None)
    if conn is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(SCHEMA)
        migrate(conn)
        _local.conn = conn
    return conn


@contextmanager
def tx(path: Path) -> Iterator[sqlite3.Connection]:
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]
