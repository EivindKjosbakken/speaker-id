"""Speaker identification for Soniox diarization output.

Two engines:

* `local` (default, and the only one that works) — each Soniox speaker's own
  audio is concatenated into one voice sample and handed to the `local/`
  Swift CLI's `speakerid match` / `speakerid enroll` subcommands. Those run the
  same WeSpeaker ResNet34 256-d embedding, the same
  `0.5*centroid + 0.5*max-sample` score and the same 0.70/0.65 thresholds as
  `local/ speakerid process`, against the same `~/.speakerid` database — so a
  person enrolled by either variant is recognised by the other.

* `soniox` — native Soniox speaker identification / voice enrolment. The
  current v1 API has no such feature (see soniox/README.md), so this engine
  raises with a pointer to the research note rather than pretending.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_BIN_CANDIDATES = (
    "local/SpeakerID/.build/release/speakerid",
    "../local/SpeakerID/.build/release/speakerid",
)


class IdentifyError(RuntimeError):
    pass


def resolve_speakerid_bin(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise IdentifyError(f"--speakerid-bin {path} does not exist")
        return path
    found = shutil.which("speakerid")
    if found:
        return Path(found)
    roots = [Path.cwd(), Path(__file__).resolve().parent]
    for root in roots:
        cur = root
        for _ in range(8):
            for rel in DEFAULT_BIN_CANDIDATES:
                cand = cur / rel
                if cand.is_file():
                    return cand.resolve()
            cur = cur.parent
    raise IdentifyError(
        "Could not find the local/ speakerid binary. Build it with "
        "`cd local/SpeakerID && swift build -c release`, or pass --speakerid-bin."
    )


def _run_json(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise IdentifyError(f"{args[0]} {args[1]} failed: {proc.stderr.strip()[-2000:]}")
    # The Swift CLI prints CoreML profiling lines to stderr; stdout is pure JSON.
    out = proc.stdout.strip()
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        raise IdentifyError(f"{args[1]} did not return JSON: {out[:400]}") from exc


@dataclass
class SpeakerIdentity:
    speaker: str
    decision: str  # auto | suggested | unknown | labeled
    person_name: str | None
    score: float | None
    all_scores: list[dict[str, Any]] = field(default_factory=list)
    voice_sample_path: str | None = None
    voice_sample_seconds: float = 0.0
    clip_path: str | None = None
    note: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "speaker": self.speaker,
            "decision": self.decision,
            "personName": self.person_name,
            "score": round(self.score, 4) if self.score is not None else None,
            "allScores": self.all_scores,
            "voiceSamplePath": self.voice_sample_path,
            "voiceSampleSeconds": round(self.voice_sample_seconds, 1),
            "clipPath": self.clip_path,
            "note": self.note,
        }


class LocalEngine:
    """Identification through the `local/` Swift CLI and the shared people DB."""

    name = "local"

    def __init__(self, binary: Path, db: Path) -> None:
        self.binary = binary
        self.db = db

    def enroll(self, wav: Path, name: str, source: str) -> None:
        proc = subprocess.run(
            [
                str(self.binary), "enroll", str(wav),
                "--name", name, "--db", str(self.db), "--source", source,
                "--cluster-id", wav.stem,
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise IdentifyError(f"speakerid enroll failed: {proc.stderr.strip()[-2000:]}")

    def match(self, wav: Path) -> dict[str, Any]:
        return _run_json([str(self.binary), "match", str(wav), "--db", str(self.db)])

    def thresholds(self) -> dict[str, float]:
        cfg = self.db / "config.json"
        if cfg.is_file():
            data = json.loads(cfg.read_text(encoding="utf-8"))
            return {
                "autoThreshold": float(data.get("autoThreshold", 0.70)),
                "suggestThreshold": float(data.get("suggestThreshold", 0.65)),
                "centroidWeight": float(data.get("centroidWeight", 0.5)),
            }
        return {"autoThreshold": 0.70, "suggestThreshold": 0.65, "centroidWeight": 0.5}


class SonioxEngine:
    """Placeholder for native Soniox speaker identification."""

    name = "soniox"

    def __init__(self, *_: object, **__: object) -> None:
        raise IdentifyError(
            "Soniox has no speaker identification / voice enrolment in the current v1 API "
            "(https://api.soniox.com/v1). `enable_speaker_identification` and "
            "`cand_speaker_names` existed only in the deprecated legacy gRPC API; the current "
            "API offers anonymous diarization only. See soniox/README.md for the citations. "
            "Use --id-engine local."
        )
