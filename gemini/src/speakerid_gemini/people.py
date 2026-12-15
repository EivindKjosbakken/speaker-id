"""The people database: enrolled voices and their reference clips.

Layout on disk::

    <db>/people.json                 index (see PeopleDB.data)
    <db>/samples/<slug>/001.wav      3-10 s enrollment clips, 16 kHz mono

people.json::

    {"schema_version": 1,
     "people": [{"id": "alice", "name": "Alice", "created_at": "...",
                 "samples": [{"file": "samples/alice/001.wav", "duration_s": 8.0,
                              "added_at": "...", "source": "meeting-en-1.mp3"}]}]}
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
MIN_SAMPLE_S = 3.0
MAX_SAMPLE_S = 10.0


class PeopleError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "person"


@dataclass
class Person:
    id: str
    name: str
    created_at: str = field(default_factory=_now)
    samples: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict) -> "Person":
        return cls(
            id=raw["id"],
            name=raw["name"],
            created_at=raw.get("created_at", _now()),
            samples=list(raw.get("samples", [])),
        )

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "created_at": self.created_at, "samples": self.samples}


class PeopleDB:
    def __init__(self, root: Path):
        self.root = Path(root).expanduser()
        self.index_path = self.root / "people.json"
        self.people: list[Person] = []
        self._load()

    # ---------------------------------------------------------------- storage

    def _load(self) -> None:
        if not self.index_path.is_file():
            return
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        version = raw.get("schema_version", 1)
        if version > SCHEMA_VERSION:
            raise PeopleError(f"{self.index_path} uses schema {version}, this build understands {SCHEMA_VERSION}")
        self.people = [Person.from_dict(p) for p in raw.get("people", [])]

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": SCHEMA_VERSION, "people": [p.to_dict() for p in self.people]}
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.index_path)

    # ------------------------------------------------------------- accessors

    def get(self, name_or_id: str) -> Person | None:
        needle = name_or_id.strip().lower()
        for person in self.people:
            if person.id == needle or person.name.lower() == needle:
                return person
        return None

    def require(self, name_or_id: str) -> Person:
        person = self.get(name_or_id)
        if person is None:
            known = ", ".join(p.name for p in self.people) or "(none)"
            raise PeopleError(f"no person named {name_or_id!r} in {self.root}. Known: {known}")
        return person

    def ensure(self, name: str) -> Person:
        person = self.get(name)
        if person:
            return person
        base = slugify(name)
        slug, n = base, 1
        while any(p.id == slug for p in self.people):
            n += 1
            slug = f"{base}-{n}"
        person = Person(id=slug, name=name.strip())
        self.people.append(person)
        return person

    def sample_paths(self, person: Person) -> list[Path]:
        return [self.root / s["file"] for s in person.samples]

    def enrolled(self) -> list[Person]:
        return [p for p in self.people if p.samples]

    # --------------------------------------------------------------- mutation

    def add_sample(self, name: str, clip: Path, *, duration_s: float | None = None, source: str | None = None) -> Person:
        """Copy `clip` into the DB as an enrollment sample for `name` (created if new)."""
        clip = Path(clip)
        if not clip.is_file():
            raise PeopleError(f"sample clip not found: {clip}")
        person = self.ensure(name)
        dest_dir = self.root / "samples" / person.id
        dest_dir.mkdir(parents=True, exist_ok=True)
        index = len(person.samples) + 1
        while (dest_dir / f"{index:03d}.wav").exists():
            index += 1
        dest = dest_dir / f"{index:03d}.wav"
        shutil.copy2(clip, dest)
        person.samples.append(
            {
                "file": str(dest.relative_to(self.root)),
                "duration_s": round(duration_s, 2) if duration_s else None,
                "added_at": _now(),
                "source": source,
            }
        )
        self.save()
        return person

    def rename(self, old: str, new: str) -> Person:
        person = self.require(old)
        if self.get(new) and self.get(new) is not person:
            raise PeopleError(f"{new!r} already exists - use `people merge {old} {new}` instead")
        person.name = new.strip()
        self.save()
        return person

    def merge(self, source_name: str, target_name: str) -> Person:
        """Move every sample from `source` into `target`, then delete `source`."""
        source = self.require(source_name)
        target = self.require(target_name)
        if source is target:
            raise PeopleError("cannot merge a person into themselves")
        dest_dir = self.root / "samples" / target.id
        dest_dir.mkdir(parents=True, exist_ok=True)
        index = len(target.samples) + 1
        for sample in source.samples:
            src_path = self.root / sample["file"]
            while (dest_dir / f"{index:03d}.wav").exists():
                index += 1
            dest = dest_dir / f"{index:03d}.wav"
            if src_path.is_file():
                shutil.move(str(src_path), dest)
            moved = dict(sample)
            moved["file"] = str(dest.relative_to(self.root))
            moved["merged_from"] = source.name
            target.samples.append(moved)
            index += 1
        shutil.rmtree(self.root / "samples" / source.id, ignore_errors=True)
        self.people.remove(source)
        self.save()
        return target

    def delete(self, name: str) -> str:
        person = self.require(name)
        shutil.rmtree(self.root / "samples" / person.id, ignore_errors=True)
        self.people.remove(person)
        self.save()
        return person.name
