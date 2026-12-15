"""`speakerid-soniox` — Soniox diarization + speaker identification.

    speakerid-soniox process <audio> --language en|no --db ~/.speakerid \
        [--label SPEAKER_00=Name ...] [--soniox-json existing.json]
    speakerid-soniox people list --db ~/.speakerid        # shells out to local/
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import audio, report, soniox_api, turns as turnlib
from .identify import IdentifyError, LocalEngine, SonioxEngine, SpeakerIdentity, resolve_speakerid_bin

DEFAULT_DB = str(Path.home() / ".speakerid")

# Below this much speech the embedding model has nothing to work with and the
# Swift CLI reports "no speech". Diarizers emit such slivers as phantom
# speakers, so they are reported as unidentifiable rather than fatal.
MIN_SAMPLE_SECONDS = 1.5


# --------------------------------------------------------------------------- #
# process
# --------------------------------------------------------------------------- #
def cmd_process(args: argparse.Namespace) -> int:
    t_start = time.time()
    timings: dict[str, float] = {}

    src = Path(args.audio).expanduser().resolve()
    if not src.is_file():
        sys.exit(f"No such file: {src}")
    out_dir = Path(args.out).expanduser() if args.out else src.with_suffix(".soniox-speakerid")
    out_dir.mkdir(parents=True, exist_ok=True)
    db = Path(args.db).expanduser()

    if args.id_engine == "soniox":
        SonioxEngine()  # always raises, with the citation
    binary = resolve_speakerid_bin(args.speakerid_bin)
    engine = LocalEngine(binary, db)

    # --- 1. audio ---------------------------------------------------------- #
    t = time.time()
    wav = out_dir / "audio-16k.wav"
    audio.to_mono16k(src, wav)
    duration_s = audio.duration_seconds(wav)
    timings["audioConversionSeconds"] = time.time() - t
    _log(f"audio      {timings['audioConversionSeconds']:.1f}s — {report.hms(duration_s)} @ 16 kHz mono")

    # --- 2. Soniox --------------------------------------------------------- #
    t = time.time()
    if args.soniox_json:
        response = soniox_api.load_saved(Path(args.soniox_json).expanduser())
        _log(f"soniox     reused {args.soniox_json} (no new API call, no new cost)")
    else:
        with soniox_api.SonioxClient() as client:
            response = client.transcribe(
                wav,
                reference=src.stem,
                language=args.language,
                model=args.model,
            )
        _log(f"soniox     {time.time() - t:.1f}s — {args.model}, diarization on")
    timings["sonioxSeconds"] = time.time() - t
    if not response.diarization_enabled:
        sys.exit(
            "This Soniox response has no speaker labels (diarization was off). "
            "Re-run without --soniox-json to transcribe with enable_speaker_diarization=true."
        )
    if response.audio_duration_s <= 0:
        response.transcription["audio_duration_ms"] = int(duration_s * 1000)

    # --- 3. turns ---------------------------------------------------------- #
    t = time.time()
    turns = turnlib.group(response.tokens)
    stats = turnlib.speaker_stats(turns)
    timings["turnGroupingSeconds"] = time.time() - t
    word_count = sum(t_.word_count for t_ in turns)
    _log(
        f"turns      {timings['turnGroupingSeconds']:.1f}s — {len(stats)} speakers, "
        f"{len(turns)} turns, {word_count} words"
    )

    # --- 4. one voice sample per speaker ----------------------------------- #
    t = time.time()
    voice_dir = out_dir / "voice"
    samples: dict[str, Path] = {}
    too_short: dict[str, float] = {}
    for speaker in stats:
        spans = turnlib.enrolment_spans(
            turns, speaker, min_turn_s=args.min_turn_seconds, budget_s=args.voice_seconds
        )
        have = sum(end - start for start, end in spans)
        if have < MIN_SAMPLE_SECONDS:
            # The embedding model needs real speech; a fraction of a second of
            # audio makes it fail outright. Diarizers routinely emit such
            # slivers, so report them instead of crashing the run.
            too_short[speaker] = have
            _log(
                f"skip       {speaker} — only {have:.1f}s of speech, below the "
                f"{MIN_SAMPLE_SECONDS:.1f}s an embedding needs"
            )
            continue
        path = audio.concat_spans(wav, spans, voice_dir / f"{speaker}.wav")
        samples[speaker] = path
    timings["voiceSampleSeconds"] = time.time() - t

    # --- 5. explicit labels (enrolment into the shared DB) ------------------ #
    t = time.time()
    labeled: dict[str, str] = {}
    for spec in args.label:
        if "=" not in spec:
            sys.exit(f"Bad --label value '{spec}'. Expected SPEAKER_XX=Name.")
        sid, name = spec.split("=", 1)
        sid = sid.strip().upper()
        if not name.strip():
            sys.exit(f"Bad --label value '{spec}'. Expected SPEAKER_XX=Name.")
        if sid not in samples:
            sys.exit(f"No speaker '{sid}' in this run. Found: {', '.join(sorted(samples))}")
        engine.enroll(samples[sid], name.strip(), source=src.name)
        labeled[sid] = name.strip()
        _log(f"enrolled   {sid} → {name.strip()} ({audio.duration_seconds(samples[sid]):.1f}s of voice sample)")

    # --- 6. matching (after enrolment, like local/) ------------------------- #
    identities: list[SpeakerIdentity] = []
    for speaker in sorted(stats, key=lambda s: -stats[s]["speechSeconds"]):
        path = samples.get(speaker)
        if path is None:
            ident = SpeakerIdentity(speaker, "unknown", None, None)
            ident.note = (
                f"too little speech to embed ({too_short.get(speaker, 0.0):.1f}s "
                f"< {MIN_SAMPLE_SECONDS:.1f}s)"
            )
            identities.append(ident)
            continue
        m = engine.match(path)
        if speaker in labeled:
            score = next(
                (s["combined"] for s in m["allScores"] if s["name"] == labeled[speaker]), None
            )
            identities.append(
                SpeakerIdentity(
                    speaker, "labeled", labeled[speaker], score, m["allScores"],
                    str(path), m["seconds"],
                )
            )
        else:
            identities.append(
                SpeakerIdentity(
                    speaker, m["decision"], m.get("personName"), m.get("score"),
                    m["allScores"], str(path), m["seconds"],
                )
            )
    timings["identificationSeconds"] = time.time() - t

    # --- 7. clips for whoever we could not place ---------------------------- #
    t = time.time()
    pcm = audio.read_samples(wav)
    clip_dir = out_dir / "clips"
    for ident in identities:
        if ident.decision in ("auto", "labeled"):
            continue
        clip = _best_clip(turns, ident.speaker, pcm)
        if clip is None:
            continue
        start, dur = clip
        path = clip_dir / f"{ident.speaker}.wav"
        audio.to_mono16k(wav, path, start_s=start, duration_s=dur)
        ident.clip_path = str(path)
    timings["clipExtractionSeconds"] = time.time() - t

    # --- 8. outputs --------------------------------------------------------- #
    names = {
        i.speaker: (i.person_name or i.speaker) if i.decision in ("auto", "labeled") else i.speaker
        for i in identities
    }
    for turn in turns:
        turn.name = names.get(turn.speaker)
    timings["totalSeconds"] = time.time() - t_start
    thresholds = engine.thresholds()
    speakers_out = []
    for ident in identities:
        entry = dict(stats[ident.speaker])
        entry.update(ident.as_dict())
        speakers_out.append(entry)

    result: dict[str, Any] = {
        "input": str(src),
        "audioDurationSeconds": round(duration_s, 3),
        "language": args.language,
        "asrEngine": f"Soniox {response.transcription.get('model') or args.model} (async, diarization on)",
        "idEngine": "local (shared ~/.speakerid, WeSpeaker ResNet34 via local/ speakerid match)",
        "embeddingModel": "WeSpeaker ResNet34 256-d (FluidAudio Embedding.mlmodelc)",
        "autoThreshold": thresholds["autoThreshold"],
        "suggestThreshold": thresholds["suggestThreshold"],
        "speakers": speakers_out,
        "mapping": names,
        "turns": [t_.as_dict() for t_ in turns],
        "wordCount": word_count,
        "sonioxReused": response.reused,
        "sonioxTranscriptionId": response.transcription.get("id"),
        "cost": response.cost_estimate(),
        "timings": {k: round(v, 3) for k, v in timings.items()},
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "transcript.md").write_text(
        report.transcript_markdown(result, turns, names), encoding="utf-8"
    )

    print("")
    print("Speakers:")
    for ident in identities:
        st = stats[ident.speaker]
        dur = f"{st['speechSeconds']:.0f}s, {st['speechShare'] * 100:.0f}%"
        if ident.decision == "labeled":
            print(f"  {ident.speaker} — enrolled as {ident.person_name} ({dur})")
        elif ident.decision == "auto":
            print(f"  {ident.speaker} — {ident.person_name} (score {ident.score:.3f}, {dur})")
        elif ident.decision == "suggested":
            print(
                f"  {ident.speaker} — MAYBE {ident.person_name} (score {ident.score:.3f}, "
                f"below auto {thresholds['autoThreshold']:.2f}, {dur})"
            )
        else:
            hint = f" best {ident.score:.3f}" if ident.score is not None else ""
            if ident.note:
                hint += f", {ident.note}"
            print(f"  {ident.speaker} — unknown ({dur}{hint})")
        if ident.clip_path:
            print(
                f"      UNKNOWN {ident.speaker} — listen: {ident.clip_path} — "
                f"label with --label {ident.speaker}=Name"
            )
    print("")
    cost = result["cost"]
    billed = "billed now" if cost["billedThisRun"] else "already paid (reused JSON)"
    print(
        f"cost: ~${cost['estimatedUsd']:.3f} for {cost['audioHours']:.2f} h @ "
        f"${cost['usdPerAudioHour']:.2f}/h — {billed}"
    )
    print(
        "timings: "
        + " | ".join(f"{k.replace('Seconds', '')} {v:.1f}" for k, v in result["timings"].items())
    )
    print(f"wrote {out_dir}/transcript.md and result.json")
    return 0


def _best_clip(
    turns: list[turnlib.Turn], speaker: str, pcm: Any, rate: int = audio.SAMPLE_RATE
) -> tuple[float, float] | None:
    """Highest-energy 3–10 s window inside one of that speaker's own turns."""
    best: tuple[float, float, float] | None = None
    for turn in turns:
        if turn.speaker != speaker:
            continue
        dur = min(10.0, turn.duration_s)
        if dur < 3.0:
            continue
        start = turn.start_s + max(0.0, (turn.duration_s - dur) / 2)
        energy = audio.rms(pcm, int(start * rate), int((start + dur) * rate))
        score = energy * dur
        if best is None or score > best[2]:
            best = (start, dur, score)
    if best is None:
        return None
    return best[0], best[1]


# --------------------------------------------------------------------------- #
# people — delegated to local/, which owns the database
# --------------------------------------------------------------------------- #
def cmd_usage(args: argparse.Namespace) -> int:
    """Real billed Soniox cost for a UTC day window (GET /v1/usage/summary)."""
    start = f"{args.since}T00:00:00Z"
    end = f"{args.until or args.since}T00:00:00Z"
    if end <= start:
        from datetime import date, timedelta

        y, m, d = (int(x) for x in args.since.split("-"))
        end = (date(y, m, d) + timedelta(days=1)).isoformat() + "T00:00:00Z"
    with soniox_api.SonioxClient() as client:
        summary = client.usage_summary(start, end)
    total = summary.get("total") or {}
    ms = float(total.get("total_input_audio_duration_ms") or 0)
    usd = float(total.get("total_cost_usd") or 0)
    hours = ms / 3_600_000
    print(f"window     {start} .. {end}")
    print(f"requests   {total.get('total_num_requests')}")
    print(f"audio      {hours:.3f} h")
    print(f"cost       ${usd:.4f}" + (f"  (${usd / hours:.4f}/h)" if hours else ""))
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def cmd_people(args: argparse.Namespace) -> int:
    binary = resolve_speakerid_bin(args.speakerid_bin)
    cmd = [str(binary), "people", *args.rest]
    if "--db" not in args.rest:
        cmd += ["--db", args.db]
    return subprocess.run(cmd).returncode


def _log(msg: str) -> None:
    sys.stderr.write(f"[speakerid-soniox] {msg}\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="speakerid-soniox",
        description="Soniox async diarization + speaker identification against the shared ~/.speakerid database.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    proc = sub.add_parser("process", help="Transcribe + diarize with Soniox, then identify speakers.")
    proc.add_argument("audio", help="Audio or video file (anything ffmpeg can decode).")
    proc.add_argument("--language", default="en", help="Soniox language hint: en, no, ... (default en).")
    proc.add_argument("--db", default=DEFAULT_DB, help="People database directory (shared with local/).")
    proc.add_argument("--out", help="Output directory. Default <input>.soniox-speakerid")
    proc.add_argument(
        "--label", action="append", default=[],
        help="Enrol a speaker under a name, e.g. --label SPEAKER_00=Alice. Repeatable.",
    )
    proc.add_argument(
        "--soniox-json",
        help="Reuse an already-fetched Soniox response ({upload,transcription,transcript}) instead of paying again.",
    )
    proc.add_argument(
        "--id-engine", choices=("local", "soniox"), default="local",
        help="Speaker identification engine. 'soniox' does not exist in the current API; see README.",
    )
    proc.add_argument("--model", default=soniox_api.DEFAULT_MODEL, help="Soniox model id.")
    proc.add_argument("--speakerid-bin", help="Path to local/'s speakerid binary.")
    proc.add_argument(
        "--voice-seconds", type=float, default=60.0,
        help="Seconds of speech per speaker to build the voice sample from (default 60).",
    )
    proc.add_argument(
        "--min-turn-seconds", type=float, default=2.0,
        help="Shortest turn allowed into the voice sample (default 2).",
    )
    proc.set_defaults(func=cmd_process)

    usage = sub.add_parser("usage", help="Real billed Soniox cost for a UTC day window.")
    usage.add_argument("--since", required=True, help="First UTC day, YYYY-MM-DD.")
    usage.add_argument("--until", help="Exclusive end day, YYYY-MM-DD (default: --since + 1 day).")
    usage.add_argument("--json", action="store_true", help="Also print the raw summary.")
    usage.set_defaults(func=cmd_usage)

    people = sub.add_parser(
        "people", help="Manage the shared people database (delegates to local/ speakerid people)."
    )
    people.add_argument("--db", default=DEFAULT_DB)
    people.add_argument("--speakerid-bin")
    people.add_argument("rest", nargs=argparse.REMAINDER)
    people.set_defaults(func=cmd_people)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (IdentifyError, audio.AudioError, soniox_api.SonioxError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
