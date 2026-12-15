"""API-key loading.

The key is read from the process environment or from a KEY=VALUE env file. It is
never printed, logged, echoed into argv or written into the repository - only the
key's *source* is reported, and only as a path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ENV_FILE = Path.home() / ".config/speakerid/gemini.env"
ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


class CredentialError(RuntimeError):
    pass


@dataclass(frozen=True)
class Credentials:
    api_key: str
    source: str  # human-readable provenance, never the value

    def __repr__(self) -> str:  # defensive: keep the key out of tracebacks
        return f"Credentials(source={self.source!r}, api_key=<redacted>)"


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key] = value
    return out


def load_credentials(env_file: Path | None = DEFAULT_ENV_FILE) -> Credentials:
    """Environment first, then the env file. Raises CredentialError if neither has a key."""
    for var in ENV_VARS:
        value = os.environ.get(var)
        if value:
            return Credentials(api_key=value, source=f"environment (${var})")

    if env_file is not None:
        path = Path(env_file).expanduser()
        if path.is_file():
            parsed = _parse_env_file(path)
            for var in ENV_VARS:
                if parsed.get(var):
                    return Credentials(api_key=parsed[var], source=f"{path} (${var})")

    raise CredentialError(
        "No Gemini API key found. Export GEMINI_API_KEY, or point --env-file at a file "
        f"that defines it (default: {DEFAULT_ENV_FILE})."
    )
