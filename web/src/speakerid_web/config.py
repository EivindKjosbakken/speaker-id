"""Configuration, and the one place that touches credentials.

Values come from the process environment, then from `web/.env` (same KEY=VALUE
format as `.env.example`), then from defaults that work on this machine.

Credentials are never printed, logged or written anywhere: the Gemini key is
loaded into `os.environ` for the subprocesses that need it and only its
*source path* is ever reported. The Soniox key is not read here at all —
`soniox/` reads it from `~/.config/soniox/credentials` itself.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

WEB_ROOT = Path(__file__).resolve().parents[2]  # <repo>/web
REPO_ROOT = WEB_ROOT.parent
GEMINI_KEY_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


def parse_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines, `export` and quotes tolerated. Values are never logged."""
    out: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key.strip()] = value
    return out


def _resolve(value: str | Path, *, base: Path) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


@dataclass(frozen=True)
class Settings:
    db_dir: Path  # shared embedding DB: local + soniox
    gemini_db_dir: Path  # gemini's own clip DB
    local_bin: Path
    soniox_project: Path
    gemini_project: Path
    gemini_env_file: Path
    data_dir: Path
    host: str
    port: int
    uv_bin: str
    ffmpeg_bin: str
    worker: bool  # does this process run the queue, or only serve pages?

    # ---------------------------------------------------------------- derived
    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "app.sqlite"

    @property
    def recordings_dir(self) -> Path:
        return self.data_dir / "recordings"

    @property
    def voice_samples_dir(self) -> Path:
        """Our own copies of the audio each local enrolment was made from."""
        return self.data_dir / "voice-samples"

    def engine_available(self, engine: str) -> tuple[bool, str]:
        if engine == "local":
            if self.local_bin.is_file():
                return True, f"{self.local_bin}"
            return False, (
                f"{self.local_bin} not built — run: cd local/SpeakerID && swift build -c release"
            )
        if engine == "soniox":
            key_file = Path("~/.config/soniox/credentials").expanduser()
            if os.environ.get("SONIOX_API_KEY"):
                return True, "SONIOX_API_KEY (environment)"
            if key_file.is_file():
                return True, str(key_file)
            return False, f"no Soniox key in $SONIOX_API_KEY or {key_file}"
        if engine == "gemini":
            for var in GEMINI_KEY_VARS:
                if os.environ.get(var):
                    return True, f"${var}"
            return False, (
                f"no Gemini key in ${'/$'.join(GEMINI_KEY_VARS)} or {self.gemini_env_file}"
            )
        return False, f"unknown engine {engine!r}"


@lru_cache(maxsize=1)
def settings() -> Settings:
    env: dict[str, str] = {}
    env.update(parse_env_file(WEB_ROOT / ".env"))
    env.update({k: v for k, v in os.environ.items() if k.startswith("SPEAKERID_")})

    def get(key: str, default: str) -> str:
        return env.get(key) or default

    gemini_env_file = Path(
        get("SPEAKERID_GEMINI_ENV_FILE", "~/.config/speakerid/gemini.env")
    ).expanduser()

    # Load the Gemini key into this process so the gemini CLI inherits it. The
    # value is never echoed; only the path is ever shown.
    if not any(os.environ.get(v) for v in GEMINI_KEY_VARS) and gemini_env_file.is_file():
        parsed = parse_env_file(gemini_env_file)
        for var in GEMINI_KEY_VARS:
            if parsed.get(var):
                os.environ[var] = parsed[var]
                break

    return Settings(
        db_dir=_resolve(get("SPEAKERID_DB", "~/.speakerid"), base=REPO_ROOT),
        gemini_db_dir=_resolve(get("SPEAKERID_GEMINI_DB", "~/.speakerid/people"), base=REPO_ROOT),
        local_bin=_resolve(
            get("SPEAKERID_LOCAL_BIN", "local/SpeakerID/.build/release/speakerid"), base=REPO_ROOT
        ),
        soniox_project=_resolve(get("SPEAKERID_SONIOX_PROJECT", "soniox"), base=REPO_ROOT),
        gemini_project=_resolve(get("SPEAKERID_GEMINI_PROJECT", "gemini"), base=REPO_ROOT),
        gemini_env_file=gemini_env_file,
        data_dir=_resolve(get("SPEAKERID_WEB_DATA", "data"), base=WEB_ROOT),
        host=get("SPEAKERID_WEB_HOST", "127.0.0.1"),
        port=int(get("SPEAKERID_WEB_PORT", "8008")),
        uv_bin=shutil.which("uv") or "uv",
        ffmpeg_bin=next(
            (p for p in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg") if Path(p).is_file()),
            shutil.which("ffmpeg") or "ffmpeg",
        ),
        # A second server started against the same data (to look at it, or to
        # try a change) must not run the first one's queue: SPEAKERID_WEB_WORKER=0
        # serves every page and touches no recording.
        worker=get("SPEAKERID_WEB_WORKER", "1").strip().lower() not in ("0", "false", "no"),
    )
