#!/usr/bin/env python3
"""Run both speaker-id variants on one recording and put the answers side by side.

    python3 compare/compare.py AUDIO --language en
    python3 compare/compare.py AUDIO --language no --truth truth.rttm
    python3 compare/compare.py AUDIO --gemini-result A/result.json --local-result B/result.json

The two variants:

* ``gemini/``  - ``speakerid-gemini process <file> --language .. --db .. --out ..``
                 (run through ``uv run`` inside ``gemini/``)
* ``local/``   - ``speakerid process <file> --language .. --db .. --out ..``
                 (the Swift binary at ``local/SpeakerID/.build/release/speakerid``)

Both write ``<out>/result.json``. The two schemas are *not* identical, so this
script normalises them:

    gemini   turns[] {speaker, name, start_s, end_s, text}
             speakers[] {label, name, confidence, talk_time_s}
    local    turns[] {speakerId, displayName, start, end, text}
             speakers[] {speakerId, personName, score, decision, totalSpeechSeconds}

Anything unrecognised falls back to whichever of those key sets is present, so a
schema drift on either side degrades to a clear error rather than silent nonsense.

Stdlib only, so it runs under any Python 3.9+ on the machine.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
GEMINI_DIR = REPO / "gemini"
LOCAL_BIN = REPO / "local" / "SpeakerID" / ".build" / "release" / "speakerid"

FRAME_S = 0.01  # resolution of the overlap metrics


# --------------------------------------------------------------------- loading


class Run:
    """One variant's normalised result."""

    def __init__(self, name: str, payload: dict, wall_s: float | None, cost_usd: float | None):
        self.name = name
        self.payload = payload
        self.turns = _normalise_turns(payload, name)
        self.wall_s = wall_s if wall_s is not None else _reported_wall(payload)
        self.cost_usd = cost_usd if cost_usd is not None else _reported_cost(payload)
        self.duration_s = _reported_duration(payload, self.turns)

    @property
    def labels(self) -> list[str]:
        seen: list[str] = []
        for turn in self.turns:
            if turn["speaker"] not in seen:
                seen.append(turn["speaker"])
        return seen

    def talk_time(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for turn in self.turns:
            totals[turn["speaker"]] = totals.get(turn["speaker"], 0.0) + max(0.0, turn["end"] - turn["start"])
        return totals

    def display(self, label: str) -> str:
        for turn in self.turns:
            if turn["speaker"] == label and turn.get("name"):
                return f"{turn['name']} ({label})"
        return label


def _normalise_turns(payload: dict, origin: str) -> list[dict]:
    raw = payload.get("turns") or payload.get("segments")
    if raw is None:
        raise SystemExit(f"{origin}: result.json has neither 'turns' nor 'segments'")
    turns: list[dict] = []
    for item in raw:
        if "start_s" in item:  # gemini
            speaker, start, end = item.get("speaker"), item.get("start_s"), item.get("end_s")
            name = item.get("name")
        else:  # local (Swift)
            speaker, start, end = item.get("speakerId"), item.get("start"), item.get("end")
            name = item.get("displayName")
            if name == speaker:
                name = None
        if speaker is None or start is None or end is None:
            raise SystemExit(f"{origin}: unrecognised turn shape: {list(item)[:6]}")
        turns.append(
            {
                "speaker": str(speaker),
                "name": name,
                "start": float(start),
                "end": float(end),
                "text": (item.get("text") or "").strip(),
            }
        )
    turns.sort(key=lambda t: (t["start"], t["end"]))
    return turns


def _reported_wall(payload: dict) -> float | None:
    timing = payload.get("timing_s") or {}
    if "total_s" in timing:
        return float(timing["total_s"])
    timings = payload.get("timings") or {}
    if "totalSeconds" in timings:
        return float(timings["totalSeconds"])
    return None


def _reported_cost(payload: dict) -> float | None:
    cost = payload.get("cost") or {}
    if "total_usd" in cost:
        return cost["total_usd"]
    # the local variant is on-device: no per-run marginal cost at all
    if "embeddingModel" in payload or "asrEngine" in payload:
        return 0.0
    return None


def _reported_duration(payload: dict, turns: list[dict]) -> float:
    source = payload.get("source") or {}
    if "duration_s" in source:
        return float(source["duration_s"])
    if "audioDurationSeconds" in payload:
        return float(payload["audioDurationSeconds"])
    return max((t["end"] for t in turns), default=0.0)


# --------------------------------------------------------------------- running


def run_gemini(audio: Path, language: str, db: Path, out: Path, extra: list[str]) -> Run:
    cmd = [
        "uv", "run", "speakerid-gemini", "process", str(audio.resolve()),
        "--language", language, "--db", str(db.resolve()), "--out", str(out.resolve()), *extra,
    ]
    wall = _run(cmd, cwd=GEMINI_DIR, name="gemini")
    return Run("gemini", _load(out / "result.json", "gemini"), wall, None)


def run_local(audio: Path, language: str, db: Path, out: Path, extra: list[str]) -> Run:
    binary = shutil.which("speakerid") or (str(LOCAL_BIN) if LOCAL_BIN.exists() else None)
    if binary is None:
        raise SystemExit(
            f"local variant not built: {LOCAL_BIN} is missing.\n"
            "Build it with `cd local/SpeakerID && swift build -c release`, or pass "
            "--local-result <path>/result.json to compare an existing run."
        )
    cmd = [
        binary, "process", str(audio.resolve()), "--language", language,
        "--db", str(db.resolve()), "--out", str(out.resolve()), *extra,
    ]
    wall = _run(cmd, cwd=REPO, name="local")
    return Run("local", _load(out / "result.json", "local"), wall, None)


def _run(cmd: list[str], *, cwd: Path, name: str) -> float:
    print(f"[{name}] $ {' '.join(cmd)}", file=sys.stderr)
    started = time.monotonic()
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    wall = time.monotonic() - started
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-3000:] + proc.stderr[-3000:])
        raise SystemExit(f"[{name}] exited {proc.returncode}")
    return wall


def _load(path: Path, name: str) -> dict:
    if not path.is_file():
        raise SystemExit(f"[{name}] no result.json at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------- overlap metrics


def _frames(turns: list[dict], duration: float) -> list[str | None]:
    """Timeline sampled every FRAME_S, holding the speaker label or None.

    Overlapping turns: last writer wins. Both variants emit non-overlapping
    turns today, so this only matters if that changes.
    """
    count = int(duration / FRAME_S) + 1
    timeline: list[str | None] = [None] * count
    for turn in turns:
        lo = max(0, int(turn["start"] / FRAME_S))
        hi = min(count, int(turn["end"] / FRAME_S))
        for i in range(lo, hi):
            timeline[i] = turn["speaker"]
    return timeline


def best_mapping(a: list[str | None], b: list[str | None]) -> tuple[dict[str, str], float, int]:
    """Best 1-1 label mapping from a's labels to b's, by frames agreed.

    Returns (mapping, agreement_fraction, scored_frames). Frames where *both*
    sides are silent are not scored; frames where only one side speaks count as
    a miss, which is what makes this DER-like rather than a pure confusion rate.
    """
    labels_a = sorted({x for x in a if x})
    labels_b = sorted({x for x in b if x})
    scored = sum(1 for x, y in zip(a, b) if x or y)
    if not scored:
        return {}, 0.0, 0
    if not labels_a or not labels_b:
        return {}, 0.0, scored

    counts: dict[tuple[str, str], int] = {}
    for x, y in zip(a, b):
        if x and y:
            counts[(x, y)] = counts.get((x, y), 0) + 1

    small, large = (labels_a, labels_b) if len(labels_a) <= len(labels_b) else (labels_b, labels_a)
    flipped = small is labels_b

    def agreed(pairs: tuple[tuple[str, str], ...]) -> int:
        total = 0
        for one, other in pairs:
            key = (other, one) if flipped else (one, other)
            total += counts.get(key, 0)
        return total

    best_pairs: tuple[tuple[str, str], ...] = ()
    best_score = -1
    if len(large) <= 7:  # 7! = 5040 permutations, instant
        for permutation in itertools.permutations(large, len(small)):
            pairs = tuple(zip(small, permutation))
            score = agreed(pairs)
            if score > best_score:
                best_score, best_pairs = score, pairs
    else:  # greedy fallback for pathological speaker counts
        remaining = set(large)
        pairs_list: list[tuple[str, str]] = []
        for one in small:
            choice = max(remaining, key=lambda other: agreed(((one, other),)), default=None)
            if choice is None:
                break
            remaining.discard(choice)
            pairs_list.append((one, choice))
        best_pairs = tuple(pairs_list)
        best_score = agreed(best_pairs)

    mapping = {b_lbl: a_lbl for a_lbl, b_lbl in best_pairs} if flipped else dict(best_pairs)
    return mapping, best_score / scored, scored


def load_truth(path: Path) -> list[dict]:
    """Ground truth as turns. Accepts RTTM, or JSON with turns/segments."""
    if path.suffix.lower() == ".rttm":
        turns = []
        for line in path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) < 8 or fields[0] != "SPEAKER":
                continue
            start, dur = float(fields[3]), float(fields[4])
            turns.append({"speaker": fields[7], "name": None, "start": start, "end": start + dur, "text": ""})
        turns.sort(key=lambda t: t["start"])
        return turns
    return _normalise_turns(json.loads(path.read_text(encoding="utf-8")), "truth")


# ------------------------------------------------------------------- reporting


def _fmt_time(seconds: float) -> str:
    return f"{int(seconds // 60):d}:{seconds % 60:04.1f}"


def _table(rows: list[list[str]], headers: list[str]) -> str:
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) if rows else len(headers[i]) for i in range(len(headers))]
    out = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)).rstrip()]
    out.append("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        out.append("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))).rstrip())
    return "\n".join(out)


def report(gemini: Run, local: Run, truth: list[dict] | None, turn_limit: int) -> None:
    duration = max(gemini.duration_s, local.duration_s)

    print("\n=== summary ===")
    rows = [
        ["speakers found", str(len(gemini.labels)), str(len(local.labels))],
        ["turns", str(len(gemini.turns)), str(len(local.turns))],
        ["wall clock", f"{gemini.wall_s:.1f}s" if gemini.wall_s else "?", f"{local.wall_s:.1f}s" if local.wall_s else "?"],
        [
            "  x realtime",
            f"{duration / gemini.wall_s:.1f}x" if gemini.wall_s else "?",
            f"{duration / local.wall_s:.1f}x" if local.wall_s else "?",
        ],
        [
            "cost",
            f"${gemini.cost_usd:.5f}" if gemini.cost_usd is not None else "?",
            f"${local.cost_usd:.5f}" if local.cost_usd is not None else "?",
        ],
        [
            "cost / audio-min",
            f"${gemini.cost_usd / (duration / 60):.5f}" if gemini.cost_usd and duration else "$0.00000",
            f"${local.cost_usd / (duration / 60):.5f}" if local.cost_usd and duration else "$0.00000",
        ],
    ]
    print(_table(rows, ["metric", "gemini", "local"]))

    print("\n=== speaker time share ===")
    for run in (gemini, local):
        talk = run.talk_time()
        total = sum(talk.values()) or 1.0
        share = "  ".join(
            f"{run.display(label)}={talk[label]:.1f}s ({100 * talk[label] / total:.0f}%)" for label in run.labels
        )
        print(f"{run.name:7s} {share}")

    mapping, agreement, scored = best_mapping(
        _frames(gemini.turns, duration), _frames(local.turns, duration)
    )
    print("\n=== gemini vs local, frame agreement ===")
    if scored:
        print(f"best 1-1 label mapping: {mapping or '(none - a side found no speakers)'}")
        print(f"frames agreed: {100 * agreement:.1f}% of {scored} scored frames ({scored * FRAME_S:.1f}s)")
        print(f"disagreement (DER-like, includes speech/silence mismatch): {100 * (1 - agreement):.1f}%")
    else:
        print("no scored frames")

    if truth is not None:
        print("\n=== against ground truth ===")
        truth_frames = _frames(truth, duration)
        for run in (gemini, local):
            mapped, acc, n = best_mapping(_frames(run.turns, duration), truth_frames)
            print(
                f"{run.name:7s} accuracy {100 * acc:5.1f}%  DER-like error {100 * (1 - acc):5.1f}%  "
                f"({n} frames)  mapping {mapped}"
            )
        print(f"truth   speakers: {len({t['speaker'] for t in truth})}, turns: {len(truth)}")

    print(f"\n=== first {turn_limit} turns, aligned by start time ===")
    merged: list[tuple[float, str, dict]] = [(t["start"], "gemini", t) for t in gemini.turns]
    merged += [(t["start"], "local", t) for t in local.turns]
    merged.sort(key=lambda item: item[0])
    rows = []
    for _, origin, turn in merged[: turn_limit * 2]:
        who = turn.get("name") or turn["speaker"]
        text = turn["text"].replace("\n", " ")
        if len(text) > 78:
            text = text[:75] + "..."
        rows.append(
            [
                origin,
                f"{_fmt_time(turn['start'])}-{_fmt_time(turn['end'])}",
                who,
                text or "(no text)",
            ]
        )
    print(_table(rows, ["variant", "span", "speaker", "text"]))
    print(
        "\nnote: the two variants label speakers independently, so SPEAKER_00 on one side is not\n"
        "SPEAKER_00 on the other - use the mapping above."
    )


# ------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", nargs="?", type=Path, help="audio/video file to run both variants on")
    parser.add_argument("--language", default="en", choices=["en", "no"])
    parser.add_argument("--db-gemini", type=Path, default=Path("~/.speakerid-gemini").expanduser())
    parser.add_argument("--db-local", type=Path, default=Path("~/.speakerid").expanduser())
    parser.add_argument("--out", type=Path, default=Path("compare-out"), help="directory for both runs' outputs")
    parser.add_argument("--gemini-result", type=Path, help="skip running gemini; read this result.json")
    parser.add_argument("--local-result", type=Path, help="skip running local; read this result.json")
    parser.add_argument("--truth", type=Path, help="ground truth .rttm or .json for DER-like scoring")
    parser.add_argument("--turns", type=int, default=12, help="how many turns to print per variant")
    parser.add_argument("--gemini-arg", action="append", default=[], help="extra arg passed through to gemini")
    parser.add_argument("--local-arg", action="append", default=[], help="extra arg passed through to local")
    args = parser.parse_args(argv)

    if args.gemini_result:
        gemini = Run("gemini", _load(args.gemini_result, "gemini"), None, None)
    elif args.audio:
        gemini = run_gemini(args.audio, args.language, args.db_gemini, args.out / "gemini", args.gemini_arg)
    else:
        parser.error("give an AUDIO file, or --gemini-result and --local-result")

    if args.local_result:
        local = Run("local", _load(args.local_result, "local"), None, None)
    elif args.audio:
        local = run_local(args.audio, args.language, args.db_local, args.out / "local", args.local_arg)
    else:
        parser.error("give an AUDIO file, or --gemini-result and --local-result")

    truth = load_truth(args.truth) if args.truth else None
    report(gemini, local, truth, args.turns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
