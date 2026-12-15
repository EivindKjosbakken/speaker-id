"""One view over the two people databases, and enrolment into both at once.

`local/` and `soniox/` share `~/.speakerid/people.json` — voice *embeddings*,
no audio. `gemini/` keeps its own `~/.speakerid/people/` with `people.json` plus
the actual reference clips, because its identification works by sending those
clips to the model.

Naming a speaker in the web UI enrols into **both**, so whichever engine you
pick next recognises the person:

    local DB   speakerid enroll <60 s voice sample>  --name X
    gemini DB  speakerid-gemini people add X <3-10 s clip>

Reads go straight to the two JSON files (display only). Every mutation goes
through the CLIs, so the databases' own invariants stay where they belong — with
one exception, `remove_sample`: neither CLI can take a *single* sample back out,
and the review screen has to when a confirmed prediction turns out to be wrong.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from . import db as store
from . import engines
from .config import settings


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "person"


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def local_people() -> list[dict[str, Any]]:
    data = _load_json(settings().db_dir / "people.json")
    known = _local_sample_audio()
    out: list[dict[str, Any]] = []
    for person in data.get("people", []):
        samples = []
        for index, sample in enumerate(person.get("samples", [])):
            key = (sample.get("source") or "", sample.get("clusterId") or "")
            samples.append(
                {
                    "index": index,
                    "source": sample.get("source"),
                    "cluster_id": sample.get("clusterId"),
                    "duration_s": sample.get("durationSeconds"),
                    "added_at": sample.get("addedAt"),
                    "has_audio": key in known,
                }
            )
        out.append({"name": person.get("name", ""), "samples": samples})
    return out


def gemini_people() -> list[dict[str, Any]]:
    root = settings().gemini_db_dir
    data = _load_json(root / "people.json")
    out: list[dict[str, Any]] = []
    for person in data.get("people", []):
        samples = [
            {
                "index": index,
                "file": sample.get("file"),
                "duration_s": sample.get("duration_s"),
                "added_at": sample.get("added_at"),
                "source": sample.get("source"),
                "has_audio": (root / str(sample.get("file"))).is_file(),
            }
            for index, sample in enumerate(person.get("samples", []))
        ]
        out.append({"id": person.get("id"), "name": person.get("name", ""), "samples": samples})
    return out


def everyone() -> list[dict[str, Any]]:
    """Both databases merged by name; `engines` says which ones know the person."""
    merged: dict[str, dict[str, Any]] = {}
    for person in local_people():
        key = person["name"].lower()
        entry = merged.setdefault(
            key,
            {
                "id": slugify(person["name"]),
                "name": person["name"],
                "engines": ["local", "soniox"],
                "local_samples": [],
                "gemini_samples": [],
            },
        )
        # A database written before the rename check existed can hold the same
        # name twice; show both people's samples rather than quietly losing one.
        entry["local_samples"] = entry["local_samples"] + person["samples"]
    for person in gemini_people():
        key = person["name"].lower()
        entry = merged.setdefault(
            key,
            {
                "id": slugify(person["name"]),
                "name": person["name"],
                "engines": [],
                "local_samples": [],
                "gemini_samples": [],
            },
        )
        entry["engines"] = entry["engines"] + ["gemini"]
        entry["gemini_samples"] = person["samples"]
    for entry in merged.values():
        entry["sample_count"] = len(entry["local_samples"]) + len(entry["gemini_samples"])
        # How many *voices* this person was learned from. One enrolment writes a
        # row into each database, so adding the two counts would say "2 samples"
        # for a person named once — which is what the picker would then show.
        entry["voices"] = max(len(entry["local_samples"]), len(entry["gemini_samples"]))
        entry["seconds"] = round(
            sum(s.get("duration_s") or 0 for s in entry["local_samples"])
            + sum(s.get("duration_s") or 0 for s in entry["gemini_samples"]),
            1,
        )
    return sorted(merged.values(), key=lambda p: p["name"].lower())


def names() -> list[str]:
    return [p["name"] for p in everyone()]


def sample_owner(source: str, cluster_id: str) -> str | None:
    """Who the local database already holds this exact enrolment under, if anyone.

    `source` + `clusterId` identify one speaker in one recording, so this answers
    "have we already taught the database this voice, and as whom?" — which is
    what keeps a second click on ✓ Correct from enrolling the same clip twice.
    """
    data = _load_json(settings().db_dir / "people.json")
    for person in data.get("people", []):
        for sample in person.get("samples", []):
            if sample.get("source") == source and sample.get("clusterId") == cluster_id:
                return str(person.get("name", ""))
    return None


def find(person_id: str) -> dict[str, Any] | None:
    needle = person_id.strip().lower()
    for person in everyone():
        if person["id"] == needle or person["name"].lower() == needle:
            return person
    return None


# --------------------------------------------------------------------------- #
# our own record of the audio behind each local enrolment
# --------------------------------------------------------------------------- #
def _local_sample_audio() -> dict[tuple[str, str], str]:
    with store.tx(settings().sqlite_path) as conn:
        rows = conn.execute("SELECT source, cluster_id, path FROM local_sample_audio").fetchall()
    return {(r["source"], r["cluster_id"]): r["path"] for r in rows}


def local_sample_path(source: str, cluster_id: str) -> Path | None:
    path = _local_sample_audio().get((source, cluster_id))
    return Path(path) if path and Path(path).is_file() else None


def _remember_local_audio(source: str, cluster_id: str, name: str, path: Path) -> None:
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO local_sample_audio"
            " (source, cluster_id, person_name, path, created_at) VALUES (?,?,?,?,?)",
            (source, cluster_id, name, str(path), time.time()),
        )


# --------------------------------------------------------------------------- #
# mutation — every one of these goes through a CLI
# --------------------------------------------------------------------------- #
def enroll_everywhere(
    name: str, *, voice_wav: Path, clip_wav: Path | None, source: str, cluster_id: str
) -> dict[str, Any]:
    """Enrol one voice into both databases. Returns what each side reported."""
    report: dict[str, Any] = {"name": name, "local": None, "gemini": None}

    stored = settings().voice_samples_dir / f"{slugify(name)}-{int(time.time())}.wav"
    stored.parent.mkdir(parents=True, exist_ok=True)
    stored.write_bytes(voice_wav.read_bytes())
    try:
        report["local"] = engines.enroll_local(
            stored, name, source=source, cluster_id=cluster_id
        )
    except engines.EngineError:
        # Nothing points at this copy if the enrolment did not happen, and the
        # caller may be about to try again with a different sample.
        stored.unlink(missing_ok=True)
        raise
    _remember_local_audio(source, cluster_id, name, stored)

    if clip_wav is not None and clip_wav.is_file():
        try:
            report["gemini"] = engines.enroll_gemini(clip_wav, name)
        except engines.EngineError as exc:
            # gemini's DB is a nice-to-have here; a failure there must not lose
            # the local enrolment that already succeeded.
            report["gemini"] = f"failed: {exc}"
    else:
        report["gemini"] = "skipped: no 3-10 s clip available"
    return report


# --------------------------------------------------------------------------- #
# taking one enrolment back out — the one mutation no CLI offers
#
# `speakerid people` has list / rename / merge / delete, and `speakerid-gemini
# people` has the same four: neither can remove a *single* sample. Confirming a
# prediction and then calling it wrong has to undo the sample the confirmation
# added, or the wrong person keeps learning the wrong voice — so this is the one
# place the app edits the two database files itself. Both writes go through a
# temporary file and a rename, exactly as the two CLIs write them, and each
# file is re-read immediately before it is rewritten.
# --------------------------------------------------------------------------- #
def _write_json(path: Path, payload: dict[str, Any], *, sort_keys: bool) -> None:
    tmp = path.with_name(path.name + ".web-tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=sort_keys) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _drop_local_sample(source: str, cluster_id: str) -> str | None:
    path = settings().db_dir / "people.json"
    data = _load_json(path)
    people = data.get("people")
    if not isinstance(people, list):
        return None
    removed: str | None = None
    kept: list[dict[str, Any]] = []
    for person in people:
        samples = list(person.get("samples") or [])
        left = [
            s
            for s in samples
            if not (s.get("source") == source and s.get("clusterId") == cluster_id)
        ]
        if len(left) == len(samples):
            kept.append(person)
            continue
        removed = str(person.get("name") or "")
        if left:
            person["samples"] = left
            kept.append(person)
        # else: that was their last sample. A person with none has no centroid to
        # match against, so they go with it.
    if removed is None:
        return None
    data["people"] = kept
    _write_json(path, data, sort_keys=True)
    return removed


def _drop_gemini_sample(clip: Path) -> str | None:
    root = settings().gemini_db_dir
    path = root / "people.json"
    data = _load_json(path)
    people = data.get("people")
    if not isinstance(people, list):
        return None
    removed: str | None = None
    kept: list[dict[str, Any]] = []
    for person in people:
        samples = list(person.get("samples") or [])
        left = [s for s in samples if s.get("source") != str(clip)]
        if len(left) == len(samples):
            kept.append(person)
            continue
        removed = str(person.get("name") or "")
        for sample in samples:
            if sample.get("source") == str(clip) and sample.get("file"):
                (root / str(sample["file"])).unlink(missing_ok=True)
        if left:
            person["samples"] = left
            kept.append(person)
        else:
            shutil.rmtree(root / "samples" / str(person.get("id") or ""), ignore_errors=True)
    if removed is None:
        return None
    data["people"] = kept
    _write_json(path, data, sort_keys=False)
    return removed


def _forget_local_audio(source: str, cluster_id: str) -> None:
    with store.tx(settings().sqlite_path) as conn:
        row = conn.execute(
            "SELECT path FROM local_sample_audio WHERE source = ? AND cluster_id = ?",
            (source, cluster_id),
        ).fetchone()
        conn.execute(
            "DELETE FROM local_sample_audio WHERE source = ? AND cluster_id = ?",
            (source, cluster_id),
        )
    if row:
        Path(str(row["path"])).unlink(missing_ok=True)


def remove_sample(source: str, cluster_id: str, clip_wav: Path | None) -> dict[str, Any]:
    """Undo one `enroll_everywhere`, in both databases."""
    out = {"local": _drop_local_sample(source, cluster_id), "gemini": None}
    if clip_wav is not None:
        out["gemini"] = _drop_gemini_sample(clip_wav)
    _forget_local_audio(source, cluster_id)
    return out


def _rename_in_recordings(old: str, new: str) -> None:
    """Keep already-processed transcripts pointing at the same human."""
    with store.tx(settings().sqlite_path) as conn:
        conn.execute(
            "UPDATE speakers SET person_name = ? WHERE person_name = ?", (new, old)
        )
        conn.execute(
            "UPDATE local_sample_audio SET person_name = ? WHERE person_name = ?", (new, old)
        )


def rename(person_id: str, new_name: str) -> dict[str, Any]:
    person = find(person_id)
    if person is None:
        raise engines.EngineError(f"no person {person_id!r}")
    # Check both databases before writing to either: they are renamed one after
    # the other, so a name the second one rejects would otherwise leave the two
    # disagreeing about who exists.
    taken = find(new_name)
    if taken is not None and taken["name"].lower() != person["name"].lower():
        raise engines.EngineError(
            f"{taken['name']!r} already exists — merge {person['name']!r} into them instead"
        )
    out: dict[str, Any] = {}
    if person["local_samples"]:
        out["local"] = engines.people_cli(["rename", person["name"], new_name])
    if person["gemini_samples"]:
        out["gemini"] = engines.gemini_people_cli(["rename", person["name"], new_name])
    _rename_in_recordings(person["name"], new_name)
    return out


def merge(source_id: str, target_id: str) -> dict[str, Any]:
    source, target = find(source_id), find(target_id)
    if source is None or target is None:
        raise engines.EngineError(f"no such person: {source_id!r} -> {target_id!r}")
    out: dict[str, Any] = {}
    if source["local_samples"] and target["local_samples"]:
        out["local"] = engines.people_cli(["merge", source["name"], target["name"]])
    elif source["local_samples"]:
        out["local"] = engines.people_cli(["rename", source["name"], target["name"]])
    if source["gemini_samples"] and target["gemini_samples"]:
        out["gemini"] = engines.gemini_people_cli(["merge", source["name"], target["name"]])
    elif source["gemini_samples"]:
        out["gemini"] = engines.gemini_people_cli(["rename", source["name"], target["name"]])
    _rename_in_recordings(source["name"], target["name"])
    return out


def delete(person_id: str) -> dict[str, Any]:
    person = find(person_id)
    if person is None:
        raise engines.EngineError(f"no person {person_id!r}")
    out: dict[str, Any] = {}
    if person["local_samples"]:
        out["local"] = engines.people_cli(["delete", person["name"], "--yes"])
    if person["gemini_samples"]:
        out["gemini"] = engines.gemini_people_cli(["delete", person["name"], "--yes"])
    return out
