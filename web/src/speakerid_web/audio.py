"""ffmpeg + WAV helpers.

16 kHz mono 16-bit PCM everywhere, exactly like `local/` and `soniox/`, so a
clip cut here can be fed straight into `speakerid enroll` / `speakerid match`
and lands in the same embedding space as everything already in the database.
"""

from __future__ import annotations

import array
import math
import subprocess
import wave
from pathlib import Path

from .config import settings

SAMPLE_RATE = 16_000

# What each consumer needs from a clip.
REVIEW_CLIP_MIN_S = 3.0  # gemini's enrolment floor is 3 s
REVIEW_CLIP_MAX_S = 10.0
VOICE_SAMPLE_S = 60.0  # soniox/ uses 60 s for an identification sample
VOICE_MIN_TURN_S = 2.0
MIN_EMBED_S = 1.5  # below this the embedding model has nothing to work with

# A turn has to be this loud before it is worth enrolling from: an absolute floor
# (below it there is no voice at all) and a share of the speaker's own loudest
# turn, because "loud enough" only means anything relative to this microphone.
VOICE_MIN_RMS = 0.01
VOICE_RMS_FRACTION = 0.35


class AudioError(RuntimeError):
    pass


def _run(args: list[str]) -> None:
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AudioError(f"ffmpeg failed: {proc.stderr.strip()[-2000:]}")


def to_mono16k(
    src: Path, dst: Path, *, start_s: float | None = None, duration_s: float | None = None
) -> Path:
    args = [settings().ffmpeg_bin, "-nostdin", "-v", "error", "-y"]
    if start_s is not None:
        args += ["-ss", f"{start_s:.3f}"]
    args += ["-i", str(src)]
    if duration_s is not None:
        args += ["-t", f"{duration_s:.3f}"]
    args += ["-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(dst)]
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run(args)
    return dst


def duration_seconds(wav: Path) -> float:
    with wave.open(str(wav), "rb") as fh:
        return fh.getnframes() / float(fh.getframerate())


def read_samples(wav: Path) -> array.array:
    with wave.open(str(wav), "rb") as fh:
        if fh.getsampwidth() != 2 or fh.getnchannels() != 1:
            raise AudioError(f"{wav} is not 16-bit mono PCM")
        data = fh.readframes(fh.getnframes())
    samples = array.array("h")
    samples.frombytes(data)
    return samples


def rms(samples: array.array, lo: int, hi: int, step: int = 1) -> float:
    """Loudness of one span. `step` reads every Nth sample — an estimate that is
    good to a couple of percent over seconds of audio and many times faster,
    which matters when every turn of a half-hour meeting is measured."""
    lo, hi = max(0, lo), min(len(samples), hi)
    if hi <= lo:
        return 0.0
    acc = 0.0
    count = 0
    for i in range(lo, hi, step):
        v = samples[i] / 32768.0
        acc += v * v
        count += 1
    return math.sqrt(acc / count) if count else 0.0


def loudness(wav: Path) -> float:
    """RMS of a whole file, for choosing between two candidate samples."""
    try:
        samples = read_samples(wav)
    except (AudioError, OSError, wave.Error):
        return 0.0
    return rms(samples, 0, len(samples), step=8)


def concat_spans(wav16k: Path, spans: list[tuple[float, float]], dst: Path) -> Path:
    """Exact sample slicing — no resample, no re-encode (same as soniox/)."""
    with wave.open(str(wav16k), "rb") as fh:
        params = fh.getparams()
        frames = fh.readframes(fh.getnframes())
    width = params.sampwidth * params.nchannels
    rate = params.framerate
    out = bytearray()
    for start, end in spans:
        lo = max(0, int(start * rate)) * width
        hi = min(len(frames), int(end * rate) * width)
        if hi > lo:
            out += frames[lo:hi]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as fh:
        fh.setparams(params)
        fh.writeframes(bytes(out))
    return dst


def audible_turns(
    turns: list[tuple[float, float]], samples: array.array
) -> list[tuple[float, float, float]] | None:
    """The speaker's turns that actually hold speech, with each one's loudness.

    A diarizer's *longest* turn is often its least useful: a stretch where
    somebody is mostly silent is still attributed to them. Measured on
    `2026-09-18-demo-gjennomgang`, that speaker's 91 s turn sits at RMS 0.038 and
    their 60 s turn at 0.014 while their median turn is 0.102 — so taking the
    longest turns first filled the whole enrolment sample with near-silence and
    `speakerid enroll` answered "No speech detected in audio".

    `None` when nothing clears the floor, so the caller can fall back rather than
    enrol from nothing.
    """
    scored = [
        (start, end, rms(samples, int(start * SAMPLE_RATE), int(end * SAMPLE_RATE), step=8))
        for start, end in turns
    ]
    loudest = max((level for *_, level in scored), default=0.0)
    floor = max(VOICE_MIN_RMS, loudest * VOICE_RMS_FRACTION)
    kept = [t for t in scored if t[2] >= floor]
    if sum(end - start for start, end, _ in kept) < MIN_EMBED_S:
        return None
    return kept


def enrolment_spans(
    turns: list[tuple[float, float]],
    *,
    samples: array.array | None = None,
    min_turn_s: float = VOICE_MIN_TURN_S,
    budget_s: float = VOICE_SAMPLE_S,
) -> list[tuple[float, float]]:
    """Up to `budget_s` of one speaker's best turns, in chronological order.

    Given the audio, the silent turns are dropped first and what is left is
    ranked by how much speech it holds (loudness × length) — long *and* audible.
    Without it, longest-first, which is the rule `soniox/` uses. Either way the
    output is chronological, so the concatenation stays natural speech, and a
    long uninterrupted turn is preferred because it is the least likely to hold
    a second voice.
    """
    audible = audible_turns(turns, samples) if samples is not None else None
    if audible is not None:
        long_enough = [t for t in audible if (t[1] - t[0]) >= min_turn_s] or audible
        long_enough.sort(key=lambda t: t[2] * (t[1] - t[0]), reverse=True)
        mine = [(start, end) for start, end, _ in long_enough]
    else:
        mine = [t for t in turns if (t[1] - t[0]) >= min_turn_s]
        mine.sort(key=lambda t: t[1] - t[0], reverse=True)
        if not mine:
            mine = sorted(turns, key=lambda t: t[1] - t[0], reverse=True)[:20]
    picked: list[tuple[float, float]] = []
    total = 0.0
    for turn in mine:
        if total >= budget_s:
            break
        picked.append(turn)
        total += turn[1] - turn[0]
    picked.sort(key=lambda t: t[0])
    spans: list[tuple[float, float]] = []
    remaining = budget_s
    for start, end in picked:
        if remaining <= 0:
            break
        take = min(end - start, remaining)
        spans.append((start, start + take))
        remaining -= take
    return spans


def best_clip(
    turns: list[tuple[float, float]], samples: array.array
) -> tuple[float, float] | None:
    """Highest-energy 3–10 s window inside one of the speaker's own turns."""
    best: tuple[float, float, float] | None = None
    for start_s, end_s in turns:
        length = end_s - start_s
        dur = min(REVIEW_CLIP_MAX_S, length)
        if dur < REVIEW_CLIP_MIN_S:
            continue
        start = start_s + max(0.0, (length - dur) / 2)
        score = rms(samples, int(start * SAMPLE_RATE), int((start + dur) * SAMPLE_RATE)) * dur
        if best is None or score > best[2]:
            best = (start, dur, score)
    if best is None:
        return None
    return best[0], best[1]


def write_review_clip(
    wav16k: Path,
    turns: list[tuple[float, float]],
    dst: Path,
    samples: array.array | None = None,
) -> Path | None:
    """A 3–10 s clip of one speaker, playable in the browser and long enough to enrol.

    Prefers one clean window inside a single turn; if the speaker never held the
    floor for 3 s, their turns are stitched together instead so short-turn
    speakers still get something to listen to.
    """
    if not turns:
        return None
    if samples is None:
        samples = read_samples(wav16k)
    window = best_clip(turns, samples)
    if window is not None:
        start, dur = window
        return to_mono16k(wav16k, dst, start_s=start, duration_s=dur)
    spans = enrolment_spans(turns, min_turn_s=0.0, budget_s=REVIEW_CLIP_MAX_S)
    if not spans or sum(e - s for s, e in spans) < 0.5:
        return None
    return concat_spans(wav16k, spans, dst)
