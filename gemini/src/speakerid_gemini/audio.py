"""ffmpeg helpers: probing, downmixing and clip extraction.

ffprobe is deliberately not required - the static ffmpeg build on this machine
ships without it, so duration is parsed from ffmpeg's own stderr banner.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d\d):(\d\d(?:\.\d+)?)")

# Formats Gemini accepts directly (docs: ai.google.dev/gemini-api/docs/audio).
GEMINI_AUDIO_MIME = {
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".wav": "audio/wav",
    ".m4a": "audio/m4a",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".aiff": "audio/aiff",
    ".webm": "audio/webm",
}


class AudioError(RuntimeError):
    pass


def ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise AudioError("ffmpeg not found on PATH (brew install ffmpeg).")
    return exe


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False)


def duration_s(path: Path) -> float:
    proc = _run([ffmpeg_bin(), "-hide_banner", "-i", str(path)])
    match = _DURATION_RE.search(proc.stderr)
    if not match:
        raise AudioError(f"could not read a duration from {path}:\n{proc.stderr[-600:]}")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def to_upload_audio(src: Path, dest: Path, *, codec: str = "mp3", bitrate: str = "48k") -> Path:
    """Downmix any audio/video input to 16 kHz mono for upload.

    16 kHz mono is what Gemini uses internally (it downsamples and merges channels
    anyway), so this only removes bytes we would pay to upload, not information.
    mp3 @48k keeps a one-hour meeting around 21 MB; `--codec flac` is lossless but
    roughly 10x larger.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if codec == "mp3":
        args = ["-vn", "-ar", "16000", "-ac", "1", "-b:a", bitrate]
    elif codec == "flac":
        args = ["-vn", "-ar", "16000", "-ac", "1", "-c:a", "flac"]
    else:
        raise AudioError(f"unsupported codec {codec!r} (use mp3 or flac)")
    proc = _run([ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), *args, str(dest)])
    if proc.returncode != 0 or not dest.exists():
        raise AudioError(f"ffmpeg failed converting {src}:\n{proc.stderr[-800:]}")
    return dest


def cut_clip(src: Path, start: float, end: float, dest: Path) -> Path:
    """Extract [start, end) as 16 kHz mono wav (used for unknown-speaker clips and enrollment)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    start = max(0.0, start)
    length = max(0.5, end - start)
    proc = _run(
        [
            ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(src),
            "-vn", "-ar", "16000", "-ac", "1", str(dest),
        ]
    )
    if proc.returncode != 0 or not dest.exists():
        raise AudioError(f"ffmpeg failed cutting {src} [{start}, {end}]:\n{proc.stderr[-800:]}")
    return dest


def mime_for(path: Path) -> str:
    return GEMINI_AUDIO_MIME.get(path.suffix.lower(), "application/octet-stream")
