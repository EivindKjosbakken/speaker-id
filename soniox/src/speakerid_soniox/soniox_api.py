"""Thin client for the Soniox async transcription API (https://api.soniox.com/v1).

Call pattern: files -> transcriptions -> transcript.

The API key is read from $SONIOX_API_KEY or ~/.config/soniox/credentials and is
only ever sent in an Authorization header — never placed in argv, printed or
written to any output file.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

API_BASE = "https://api.soniox.com/v1"
DEFAULT_MODEL = "stt-async-v5"
CREDENTIALS_PATH = Path.home() / ".config/soniox/credentials"

# Published Soniox pricing, async (file) tier, read 2026-09-18:
# https://soniox.com/pricing — $1.50 / 1M input audio tokens, $3.50 / 1M output
# text tokens, with ~30k input audio tokens per hour of audio and ~15k output
# text tokens per hour of speech. That is the $0.10/hour the pricing page quotes.
USD_PER_AUDIO_HOUR = 0.10
AUDIO_TOKENS_PER_HOUR = 30_000
OUTPUT_TOKENS_PER_HOUR = 15_000
USD_PER_M_AUDIO_TOKENS = 1.50
USD_PER_M_OUTPUT_TOKENS = 3.50


class SonioxError(RuntimeError):
    pass


def api_key() -> str:
    env = os.environ.get("SONIOX_API_KEY")
    if env and env.strip():
        return env.strip()
    if CREDENTIALS_PATH.is_file():
        key = CREDENTIALS_PATH.read_text(encoding="utf-8").strip()
        if key:
            return key
    raise SonioxError(
        f"No Soniox API key. Set $SONIOX_API_KEY or put it in {CREDENTIALS_PATH}."
    )


@dataclass
class SonioxResponse:
    """The `{upload, transcription, transcript}` shape a production script saves."""

    upload: dict[str, Any] | None
    transcription: dict[str, Any]
    transcript: dict[str, Any]
    reused: bool = False
    stage_seconds: dict[str, float] = field(default_factory=dict)

    @property
    def tokens(self) -> list[dict[str, Any]]:
        return self.transcript.get("tokens") or []

    @property
    def audio_duration_s(self) -> float:
        ms = self.transcription.get("audio_duration_ms")
        return float(ms) / 1000.0 if ms else 0.0

    @property
    def diarization_enabled(self) -> bool:
        if self.transcription.get("enable_speaker_diarization"):
            return True
        # Older payloads may not echo the flag; speaker-tagged tokens prove it.
        return any(t.get("speaker") for t in self.tokens)

    def cost_estimate(self) -> dict[str, Any]:
        hours = self.audio_duration_s / 3600.0
        audio_tokens = hours * AUDIO_TOKENS_PER_HOUR
        out_tokens = hours * OUTPUT_TOKENS_PER_HOUR
        return {
            "model": self.transcription.get("model"),
            "audioHours": round(hours, 4),
            "usdPerAudioHour": USD_PER_AUDIO_HOUR,
            "estimatedUsd": round(hours * USD_PER_AUDIO_HOUR, 4),
            # `total_usd` is the key `compare/compare.py` reads, so its
            # result.json loader picks up this run's real cost.
            "total_usd": round(hours * USD_PER_AUDIO_HOUR, 4),
            "estimatedUsdTokenBreakdown": round(
                audio_tokens / 1e6 * USD_PER_M_AUDIO_TOKENS
                + out_tokens / 1e6 * USD_PER_M_OUTPUT_TOKENS,
                4,
            ),
            "billedThisRun": not self.reused,
            "source": "https://soniox.com/pricing (read 2026-09-18)",
        }


def load_saved(path: Path) -> SonioxResponse:
    import json

    raw = json.loads(path.read_text(encoding="utf-8"))
    if "transcript" not in raw:
        raise SonioxError(f"{path} has no 'transcript' key; expected {{upload, transcription, transcript}}.")
    return SonioxResponse(
        upload=raw.get("upload"),
        transcription=raw.get("transcription") or {},
        transcript=raw["transcript"],
        reused=True,
    )


class SonioxClient:
    def __init__(self, timeout: float = 600.0) -> None:
        self._key = api_key()
        self._http = httpx.Client(
            base_url=API_BASE,
            timeout=timeout,
            headers={"Authorization": f"Bearer {self._key}"},
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "SonioxClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _request(self, method: str, path: str, **kw: Any) -> Any:
        last: Exception | None = None
        for attempt in range(1, 6):
            try:
                resp = self._http.request(method, path, **kw)
            except httpx.HTTPError as exc:  # network flake
                last = exc
                time.sleep(5 * attempt)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                last = SonioxError(f"{method} {path} -> {resp.status_code}")
                time.sleep(10 * attempt)
                continue
            if resp.status_code >= 400:
                raise SonioxError(f"{method} {path} failed: {resp.status_code} {resp.text[:500]}")
            return resp.json() if resp.content else None
        raise SonioxError(f"{method} {path} failed after retries: {last}")

    def upload_file(self, wav: Path, reference: str) -> dict[str, Any]:
        with wav.open("rb") as fh:
            return self._request(
                "POST",
                "/files",
                files={"file": (wav.name, fh, "audio/wav")},
                data={"client_reference_id": reference[:240]},
            )

    def create_transcription(
        self,
        file_id: str,
        *,
        model: str = DEFAULT_MODEL,
        language: str | None = None,
        context: dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "file_id": file_id,
            "enable_speaker_diarization": True,
            "enable_language_identification": True,
        }
        if language:
            body["language_hints"] = [language]
        if context:
            body["context"] = context
        return self._request("POST", "/transcriptions", json=body)

    def wait(self, transcription_id: str, poll_s: float = 5.0) -> tuple[dict[str, Any], float]:
        started = time.time()
        while True:
            status = self._request("GET", f"/transcriptions/{transcription_id}")
            if status.get("status") == "completed":
                return status, time.time() - started
            if status.get("status") == "error":
                raise SonioxError(
                    f"Soniox transcription failed: {status.get('error_type')} {status.get('error_message')}"
                )
            time.sleep(poll_s)

    def transcript(self, transcription_id: str) -> dict[str, Any]:
        return self._request("GET", f"/transcriptions/{transcription_id}/transcript")

    def usage_summary(self, start_iso: str, end_iso: str) -> dict[str, Any]:
        """Real billed cost for a UTC window (GET /v1/usage/summary)."""
        return self._request(
            "GET", "/usage/summary", params={"start_time": start_iso, "end_time": end_iso}
        )

    def transcribe(
        self,
        wav: Path,
        *,
        reference: str,
        language: str | None = None,
        model: str = DEFAULT_MODEL,
        context: dict[str, Any] | str | None = None,
    ) -> SonioxResponse:
        t0 = time.time()
        upload = self.upload_file(wav, reference)
        t_upload = time.time() - t0
        created = self.create_transcription(
            upload["id"], model=model, language=language, context=context
        )
        status, waited = self.wait(created["id"])
        transcript = self.transcript(created["id"])
        status = dict(status)
        status["elapsedSeconds"] = waited
        return SonioxResponse(
            upload=upload,
            transcription=status,
            transcript=transcript,
            reused=False,
            stage_seconds={"uploadSeconds": t_upload, "transcribeSeconds": waited},
        )
