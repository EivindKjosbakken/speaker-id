"""Running the three CLIs and normalising what they return.

Nothing here reimplements diarization, ASR or identification: each engine is the
existing command line, invoked exactly as its README documents, and its
`result.json` is read back and mapped onto one shape the web app can render.

    local   local/SpeakerID/.build/release/speakerid process ... --db ~/.speakerid
    soniox  uv run --project soniox speakerid-soniox process ... --db ~/.speakerid
    gemini  uv run --project gemini speakerid-gemini process ... --db ~/.speakerid/people
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import REPO_ROOT, settings

ENGINES = ("local", "soniox", "gemini")

# Two unknown clusters closer than this are very likely the same voice: the
# highest cross-file cosine ever measured between *different* speakers on this
# embedding is 0.616, and 0.65 is the DB's suggest floor.
SAME_VOICE_COSINE = 0.65

# `gemini` reports its own confidence in a name. Measured on this database it
# says 0.95 when it is right and 0.85 when it is guessing — it named the English
# pitch clip as a Norwegian speaker at 0.85. Below this bar the name becomes a
# suggestion for the review screen instead of a decision, which is the same
# contract `local` and `soniox` offer through their 0.70 / 0.65 thresholds.
GEMINI_AUTO_CONFIDENCE = 0.90

# How far below normal priority a batch run goes. `enroll` and `match` are not
# niced: those are what somebody is waiting for.
ENGINE_NICE = 10


class EngineError(RuntimeError):
    pass


def child_env() -> dict[str, str]:
    """The environment for a CLI subprocess.

    `VIRTUAL_ENV` is dropped: this server runs inside `web/.venv`, and `uv run
    --project soniox|gemini` would otherwise warn on every line that the active
    venv is not the project's. The Gemini key is inherited from this process
    (config.py put it there) and never appears in argv.
    """
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    return env


@dataclass
class Speaker:
    speaker_id: str
    decision: str  # auto | suggested | unknown | labeled
    person_name: str | None = None
    score: float | None = None
    speech_seconds: float = 0.0
    turn_count: int = 0
    clip_path: str | None = None
    voice_path: str | None = None
    all_scores: list[dict[str, Any]] = field(default_factory=list)
    note: str | None = None
    same_as: str | None = None


@dataclass
class Segment:
    speaker_id: str
    start_s: float
    end_s: float
    text: str


@dataclass
class Run:
    duration_s: float
    asr_engine: str
    speakers: list[Speaker]
    segments: list[Segment]
    word_count: int = 0
    cost_usd: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# invocation
# --------------------------------------------------------------------------- #
def command(
    engine: str,
    source: Path,
    out_dir: Path,
    language: str,
    *,
    soniox_json: Path | None = None,
) -> list[str]:
    cfg = settings()
    if engine == "local":
        return [
            str(cfg.local_bin), "process", str(source),
            "--language", language, "--db", str(cfg.db_dir), "--out", str(out_dir),
        ]
    if engine == "soniox":
        args = [
            cfg.uv_bin, "run", "--project", str(cfg.soniox_project), "speakerid-soniox",
            "process", str(source),
            "--language", language, "--db", str(cfg.db_dir), "--out", str(out_dir),
        ]
        if soniox_json is not None:
            args += ["--soniox-json", str(soniox_json)]
        return args
    if engine == "gemini":
        return [
            cfg.uv_bin, "run", "--project", str(cfg.gemini_project), "speakerid-gemini",
            "process", str(source),
            "--language", language, "--db", str(cfg.gemini_db_dir), "--out", str(out_dir),
        ]
    raise EngineError(f"unknown engine {engine!r}")


# Lines the CLIs print on every run that say nothing about why one failed.
_LOG_NOISE = ("$ ", "[Profiling]", "[speakerid] ")
_LOG_FAILURE = ("error", "fatal", "traceback", "exception", "usage:")


def failure_reason(log: Path, engine: str, code: int) -> str:
    """Why the CLI stopped, in one line rather than a page of its own output.

    The log holds the command line, CoreML profiling and progress lines; the
    sentence the user needs (`Error: No speech detected in audio`) is usually
    the last thing before the exit, so prefer the lines that announce a failure
    and fall back to the tail only when none of them say so.
    """
    try:
        lines = [x.strip() for x in log.read_text(encoding="utf-8", errors="replace").splitlines()]
    except OSError:
        lines = []
    # Only this run: the log is appended to, so an earlier attempt's output (and
    # the traceback the worker writes after it) would otherwise be read as ours.
    starts = [i for i, x in enumerate(lines) if x.startswith("$ ")]
    if starts:
        lines = lines[starts[-1] :]
    useful = [x for x in lines if x and not x.startswith(_LOG_NOISE)]
    flagged = [x for x in useful if x.lower().startswith(_LOG_FAILURE)]
    said = flagged[-3:] or useful[-4:]
    detail = " / ".join(said) if said else "it printed nothing"
    return f"{engine} exited {code}: {detail}"[:2000]


def be_nice() -> None:
    """Run the child at a lower priority.

    Diarization and ASR will take every core they can get, and while a hundred
    files import, every one of them is competing with somebody clicking Save.
    The import is in no hurry; the click is.
    """
    os.nice(ENGINE_NICE)


def run_engine(
    engine: str,
    source: Path,
    out_dir: Path,
    language: str,
    log: Path,
    *,
    soniox_json: Path | None = None,
) -> dict[str, Any]:
    """Run the CLI, streaming its output into `log`, and return its result.json."""
    ok, why = settings().engine_available(engine)
    if not ok:
        raise EngineError(f"engine '{engine}' is not configured: {why}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    args = command(engine, source, out_dir, language, soniox_json=soniox_json)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"$ {' '.join(args)}\n")
        fh.flush()
        proc = subprocess.run(
            args, cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT, text=True,
            env=child_env(), preexec_fn=be_nice,
        )
    if proc.returncode != 0:
        raise EngineError(failure_reason(log, engine, proc.returncode))
    result = out_dir / "result.json"
    if not result.is_file():
        raise EngineError(f"{engine} wrote no result.json in {out_dir}")
    return json.loads(result.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# normalisation
# --------------------------------------------------------------------------- #
def normalise(engine: str, raw: dict[str, Any]) -> Run:
    if engine == "local":
        return _normalise_local(raw)
    if engine == "soniox":
        return _normalise_soniox(raw)
    if engine == "gemini":
        return _normalise_gemini(raw)
    raise EngineError(f"unknown engine {engine!r}")


def _normalise_local(raw: dict[str, Any]) -> Run:
    speakers = [
        Speaker(
            speaker_id=s["speakerId"],
            decision=s["decision"],
            person_name=s.get("personName"),
            score=s.get("score"),
            speech_seconds=float(s.get("totalSpeechSeconds") or 0),
            turn_count=int(s.get("turnCount") or 0),
            clip_path=s.get("clipPath"),
            all_scores=s.get("allScores") or [],
        )
        for s in raw.get("speakers", [])
    ]
    segments = [
        Segment(t["speakerId"], float(t["start"]), float(t["end"]), t.get("text", ""))
        for t in raw.get("turns", [])
    ]
    _mark_same_voice(speakers, raw.get("similarityMatrix") or {})
    return Run(
        duration_s=float(raw.get("audioDurationSeconds") or 0),
        asr_engine=str(raw.get("asrEngine") or "local"),
        speakers=speakers,
        segments=segments,
        word_count=sum(len(s.text.split()) for s in segments),
        cost_usd=0.0,
        raw=raw,
    )


def _normalise_soniox(raw: dict[str, Any]) -> Run:
    speakers = [
        Speaker(
            speaker_id=s["speaker"],
            decision=s["decision"],
            person_name=s.get("personName"),
            score=s.get("score"),
            speech_seconds=float(s.get("speechSeconds") or 0),
            turn_count=int(s.get("turnCount") or 0),
            clip_path=s.get("clipPath"),
            voice_path=s.get("voiceSamplePath"),
            all_scores=s.get("allScores") or [],
            note=s.get("note"),
        )
        for s in raw.get("speakers", [])
    ]
    segments = [
        Segment(t["speaker"], float(t["start_s"]), float(t["end_s"]), t.get("text", ""))
        for t in raw.get("turns", [])
    ]
    cost = (raw.get("cost") or {}).get("estimatedUsd")
    return Run(
        duration_s=float(raw.get("audioDurationSeconds") or 0),
        asr_engine=str(raw.get("asrEngine") or "soniox"),
        speakers=speakers,
        segments=segments,
        word_count=int(raw.get("wordCount") or 0),
        cost_usd=float(cost) if cost is not None else None,
        raw=raw,
    )


def _gemini_decision(name: str | None, confidence: Any) -> str:
    """A name gemini is not sure about is a suggestion, not an answer."""
    if not name:
        return "unknown"
    if confidence is None:
        return "auto"
    return "auto" if float(confidence) >= GEMINI_AUTO_CONFIDENCE else "suggested"


def _normalise_gemini(raw: dict[str, Any]) -> Run:
    speakers = [
        Speaker(
            speaker_id=s["label"],
            decision=_gemini_decision(s.get("name"), s.get("confidence")),
            person_name=s.get("name"),
            score=s.get("confidence"),
            speech_seconds=float(s.get("talk_time_s") or 0),
            turn_count=int(s.get("turns") or 0),
            clip_path=s.get("clip"),
            note=s.get("reason"),
        )
        for s in raw.get("speakers", [])
    ]
    segments = [
        Segment(t["speaker"], float(t["start_s"]), float(t["end_s"]), t.get("text", ""))
        for t in raw.get("segments", raw.get("turns", []))
    ]
    source = raw.get("source") or {}
    models = raw.get("models") or {}
    return Run(
        duration_s=float(source.get("duration_s") or 0),
        asr_engine=f"Gemini {models.get('transcribe')} ({raw.get('mode')})",
        speakers=speakers,
        segments=segments,
        word_count=sum(len(s.text.split()) for s in segments),
        cost_usd=(raw.get("cost") or {}).get("total_usd"),
        raw=raw,
    )


def _mark_same_voice(speakers: list[Speaker], matrix: dict[str, Any]) -> None:
    """Flag pairs of unplaced speakers the diarizer itself thinks are one voice."""
    ids: list[str] = matrix.get("clusterIds") or []
    cc: list[list[float]] = matrix.get("clusterToCluster") or []
    if not ids or len(cc) != len(ids):
        return
    unplaced = {s.speaker_id for s in speakers if s.decision in ("unknown", "suggested")}
    by_id = {s.speaker_id: s for s in speakers}
    for i, a in enumerate(ids):
        if a not in unplaced:
            continue
        best: tuple[str, float] | None = None
        for j, b in enumerate(ids):
            if i == j or b not in unplaced:
                continue
            value = float(cc[i][j])
            if value >= SAME_VOICE_COSINE and (best is None or value > best[1]):
                best = (b, value)
        if best is not None:
            by_id[a].same_as = f"{best[0]} (cosine {best[1]:.2f})"


# --------------------------------------------------------------------------- #
# the people databases
# --------------------------------------------------------------------------- #
def enroll_local(clip: Path, name: str, *, source: str, cluster_id: str) -> str:
    """`speakerid enroll` — adds a 256-d WeSpeaker embedding to the shared DB."""
    cfg = settings()
    proc = subprocess.run(
        [
            str(cfg.local_bin), "enroll", str(clip), "--name", name,
            "--db", str(cfg.db_dir), "--source", source, "--cluster-id", cluster_id,
        ],
        capture_output=True, text=True, cwd=REPO_ROOT, env=child_env(),
    )
    if proc.returncode != 0:
        raise EngineError(f"speakerid enroll failed: {proc.stderr.strip()[-1500:]}")
    return proc.stdout.strip()


def enroll_gemini(clip: Path, name: str) -> str:
    """`speakerid-gemini people add` — copies a 3–10 s clip into gemini's DB."""
    cfg = settings()
    proc = subprocess.run(
        [
            cfg.uv_bin, "run", "--project", str(cfg.gemini_project), "speakerid-gemini",
            "people", "add", name, str(clip), "--db", str(cfg.gemini_db_dir),
        ],
        capture_output=True, text=True, cwd=REPO_ROOT, env=child_env(),
    )
    if proc.returncode != 0:
        raise EngineError(f"speakerid-gemini people add failed: {proc.stderr.strip()[-1500:]}")
    return proc.stdout.strip()


def match_local(clip: Path) -> dict[str, Any]:
    """`speakerid match` — per-person scores and the auto/suggest/unknown call."""
    cfg = settings()
    proc = subprocess.run(
        [str(cfg.local_bin), "match", str(clip), "--db", str(cfg.db_dir)],
        capture_output=True, text=True, cwd=REPO_ROOT, env=child_env(),
    )
    if proc.returncode != 0:
        raise EngineError(f"speakerid match failed: {proc.stderr.strip()[-1500:]}")
    try:
        return json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive
        raise EngineError(f"speakerid match did not return JSON: {proc.stdout[:300]}") from exc


def people_cli(args: list[str]) -> str:
    """`speakerid people ...` against the shared DB."""
    cfg = settings()
    proc = subprocess.run(
        [str(cfg.local_bin), "people", *args, "--db", str(cfg.db_dir)],
        capture_output=True, text=True, cwd=REPO_ROOT, env=child_env(),
    )
    if proc.returncode != 0:
        raise EngineError(f"speakerid people {' '.join(args)} failed: {proc.stderr.strip()[-1500:]}")
    return proc.stdout.strip()


def gemini_people_cli(args: list[str]) -> str:
    """`speakerid-gemini people ...` against gemini's own DB."""
    cfg = settings()
    proc = subprocess.run(
        [
            cfg.uv_bin, "run", "--project", str(cfg.gemini_project), "speakerid-gemini",
            "people", *args, "--db", str(cfg.gemini_db_dir),
        ],
        capture_output=True, text=True, cwd=REPO_ROOT, env=child_env(),
    )
    if proc.returncode != 0:
        raise EngineError(
            f"speakerid-gemini people {' '.join(args)} failed: {proc.stderr.strip()[-1500:]}"
        )
    return proc.stdout.strip()
