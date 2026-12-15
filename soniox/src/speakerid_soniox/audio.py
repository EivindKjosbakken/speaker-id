"""ffmpeg + WAV helpers. 16 kHz mono 16-bit PCM everywhere, same as `local/`."""

from __future__ import annotations

import array
import math
import shutil
import subprocess
import wave
from pathlib import Path

SAMPLE_RATE = 16_000


class AudioError(RuntimeError):
    pass


def ffmpeg_path() -> str:
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
        if Path(candidate).is_file():
            return candidate
    found = shutil.which("ffmpeg")
    if not found:
        raise AudioError("ffmpeg not found on PATH. Install it (brew install ffmpeg).")
    return found


def _run(args: list[str]) -> None:
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AudioError(f"ffmpeg failed: {proc.stderr.strip()[-2000:]}")


def to_mono16k(
    src: Path,
    dst: Path,
    start_s: float | None = None,
    duration_s: float | None = None,
) -> Path:
    """Decode anything ffmpeg reads into 16 kHz mono 16-bit PCM WAV."""
    args = [ffmpeg_path(), "-nostdin", "-v", "error", "-y"]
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
    """Read a 16-bit mono WAV into a signed-short array."""
    with wave.open(str(wav), "rb") as fh:
        if fh.getsampwidth() != 2 or fh.getnchannels() != 1:
            raise AudioError(f"{wav} is not 16-bit mono PCM")
        data = fh.readframes(fh.getnframes())
    samples = array.array("h")
    samples.frombytes(data)
    return samples


def rms(samples: array.array, lo: int, hi: int) -> float:
    lo = max(0, lo)
    hi = min(len(samples), hi)
    if hi <= lo:
        return 0.0
    acc = 0.0
    for i in range(lo, hi):
        v = samples[i] / 32768.0
        acc += v * v
    return math.sqrt(acc / (hi - lo))


def concat_spans(wav16k: Path, spans: list[tuple[float, float]], dst: Path) -> Path:
    """Cut `spans` out of a 16 kHz mono WAV and write them back-to-back.

    Done with the `wave` module rather than an ffmpeg filtergraph so the result
    is bit-exact sample slicing with no resampling or re-encoding.
    """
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
