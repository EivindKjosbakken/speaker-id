"""Thin wrapper over the google-genai Interactions API.

Notes learned from the SDK (google-genai 2.24.0) and the September 2026 docs:

* `client.interactions.create(...)` is the current surface; `generate_content` is
  the legacy one. Structured output goes in
  `response_format={"type": "text", "mime_type": "application/json", "schema": {...}}`
  - note the key is `schema`, and setting `response_mime_type` *instead* is a 400.
* The Files API is required above 20 MB and recommended for anything longer than
  a few seconds; uploaded files live for 48 h.
* `interaction.usage` carries per-modality token counts, which is how we can
  separate audio input tokens from text input tokens for costing.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google import genai

from . import pricing
from .audio import mime_for
from .config import Credentials

# Inline audio is base64-encoded, which inflates it by 4/3, and the WHOLE request
# (prompt + every reference clip + the meeting) must stay under 20 MB. 10 MB of
# mp3 becomes ~13.3 MB on the wire, which leaves real headroom; anything larger
# goes through the Files API. A 40-minute meeting at 48 kbit/s is ~14 MB, so this
# threshold is what keeps hour-long meetings working at all.
UPLOAD_THRESHOLD_BYTES = 10 * 1024 * 1024


class GeminiError(RuntimeError):
    pass


@dataclass
class CallUsage:
    stage: str
    model: str
    audio_tokens: int = 0
    text_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = None
    wall_s: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class UsageLedger:
    calls: list[CallUsage] = field(default_factory=list)

    def add(self, call: CallUsage) -> CallUsage:
        self.calls.append(call)
        return call

    @property
    def total_cost_usd(self) -> float | None:
        known = [c.cost_usd for c in self.calls if c.cost_usd is not None]
        if not known:
            return None
        return sum(known)

    def to_dict(self) -> dict:
        return {
            "calls": [c.to_dict() for c in self.calls],
            "total_audio_tokens": sum(c.audio_tokens for c in self.calls),
            "total_input_tokens": sum(c.input_tokens for c in self.calls),
            "total_output_tokens": sum(c.output_tokens for c in self.calls),
            "total_thought_tokens": sum(c.thought_tokens for c in self.calls),
            "total_tokens": sum(c.total_tokens for c in self.calls),
            "total_cost_usd": self.total_cost_usd,
            "cost_is_estimated_from_local_price_table": True,
        }


def _modality_tokens(entries: Any, modality: str) -> int:
    for entry in entries or []:
        name = getattr(entry, "modality", None) or (entry.get("modality") if isinstance(entry, dict) else None)
        if name == modality:
            return int(getattr(entry, "tokens", None) or entry.get("tokens", 0))
    return 0


class GeminiAudioClient:
    def __init__(self, credentials: Credentials, *, timeout_s: float = 900.0):
        self._client = genai.Client(api_key=credentials.api_key)
        self._timeout_s = timeout_s
        self.usage = UsageLedger()
        self.retry_notes: list[str] = []
        self._uploads: dict[Path, Any] = {}

    # ----------------------------------------------------------------- files

    def audio_part(self, path: Path) -> dict:
        """Return an Interactions `audio` input part, uploading when the file is large.

        Files under ~15 MB are sent inline (one fewer round trip); anything larger
        goes through the Files API, which is mandatory above 20 MB.
        """
        path = Path(path)
        size = path.stat().st_size
        if size < UPLOAD_THRESHOLD_BYTES:
            import base64

            return {
                "type": "audio",
                "data": base64.b64encode(path.read_bytes()).decode("ascii"),
                "mime_type": mime_for(path),
            }
        if path not in self._uploads:
            uploaded = self._client.files.upload(file=str(path))
            deadline = time.monotonic() + 300
            while str(getattr(uploaded, "state", "")).endswith("PROCESSING"):
                if time.monotonic() > deadline:
                    raise GeminiError(f"Files API never finished processing {path}")
                time.sleep(2)
                uploaded = self._client.files.get(name=uploaded.name)
            self._uploads[path] = uploaded
        uploaded = self._uploads[path]
        return {"type": "audio", "uri": uploaded.uri, "mime_type": uploaded.mime_type}

    def cleanup_uploads(self) -> None:
        for uploaded in self._uploads.values():
            try:
                self._client.files.delete(name=uploaded.name)
            except Exception:  # best effort; uploads expire after 48 h anyway
                pass
        self._uploads.clear()

    # ------------------------------------------------------------------ call

    def structured_call(
        self,
        *,
        stage: str,
        model: str,
        parts: list[dict],
        schema: dict,
        system_instruction: str | None = None,
        thinking_level: str = "low",
        max_output_tokens: int = 65536,
        attempts: int = 6,
        fallback_model: str | None = None,
    ) -> tuple[dict, CallUsage]:
        """One structured-JSON interaction. Returns (parsed_json, usage).

        `fallback_model` exists because of a measured, model-specific defect: on
        2026-09-18, gemini-3.8-flash returned `content_blocked` for perfectly
        innocuous Norwegian speech (4/4 attempts on one 13 s clip), while
        gemini-3.5-flash, -flash-lite, 3.1-pro and 2.5-flash all accepted the
        identical bytes 3/3. So a block is retried once on the same model and then
        re-issued on the fallback rather than failing the run.
        """
        generation_config: dict[str, Any] = {
            "max_output_tokens": max_output_tokens,
            "thinking_level": thinking_level,
        }
        kwargs: dict[str, Any] = {
            "model": model,
            "input": parts,
            "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
            "generation_config": generation_config,
            "timeout": self._timeout_s,
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction

        last_error: Exception | None = None
        active_model = model
        for attempt in range(1, attempts + 1):
            started = time.monotonic()
            try:
                response = self._client.interactions.create(**kwargs)
            except Exception as exc:  # transient 429/5xx -> back off; 4xx will re-raise below
                last_error = exc
                message = str(exc)
                retriable = any(code in message for code in ("429", "500", "502", "503", "504", "UNAVAILABLE"))
                blocked = "content_blocked" in message
                if blocked:
                    retriable = True
                    self.retry_notes.append(
                        f"{stage}: {active_model} returned content_blocked on attempt {attempt}"
                    )
                    if fallback_model and active_model != fallback_model and attempt >= 2:
                        active_model = fallback_model
                        kwargs["model"] = fallback_model
                        self.retry_notes.append(
                            f"{stage}: switched to fallback model {fallback_model} after content_blocked"
                        )
                if attempt == attempts or not retriable:
                    if blocked:
                        raise GeminiError(
                            f"{stage}: Gemini's input filter blocked this request on all {attempts} attempts "
                            f"(last model: {active_model}). This filter is known to fire non-deterministically "
                            "on innocuous speech; retry, try --model gemini-3.5-flash, or split the recording."
                        ) from exc
                    raise GeminiError(f"{stage}: Gemini call failed: {message}") from exc
                time.sleep(min(2 ** attempt, 8))
                continue
            wall = time.monotonic() - started
            usage = self._record(stage, active_model, response, wall)
            text = (response.output_text or "").strip()
            if not text:
                last_error = GeminiError(f"{stage}: model returned no text (status={response.status})")
                if attempt == attempts:
                    raise last_error
                continue
            try:
                return json.loads(text), usage
            except json.JSONDecodeError as exc:
                last_error = exc
                if attempt == attempts:
                    raise GeminiError(
                        f"{stage}: model did not return valid JSON even with a response schema. "
                        f"First 400 chars: {text[:400]}"
                    ) from exc
        raise GeminiError(f"{stage}: exhausted retries: {last_error}")

    def _record(self, stage: str, model: str, response: Any, wall_s: float) -> CallUsage:
        raw = getattr(response, "usage", None)
        audio = _modality_tokens(getattr(raw, "input_tokens_by_modality", None), "audio")
        text = _modality_tokens(getattr(raw, "input_tokens_by_modality", None), "text")
        input_tokens = int(getattr(raw, "total_input_tokens", 0) or 0)
        output_tokens = int(getattr(raw, "total_output_tokens", 0) or 0)
        thoughts = int(getattr(raw, "total_thought_tokens", 0) or 0)
        if not audio and not text:
            text = input_tokens
        call = CallUsage(
            stage=stage,
            model=model,
            audio_tokens=audio,
            text_tokens=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thought_tokens=thoughts,
            total_tokens=int(getattr(raw, "total_tokens", 0) or 0),
            # thoughts are billed at the output rate
            cost_usd=pricing.cost_usd(
                model, audio_tokens=audio, text_tokens=text, output_tokens=output_tokens + thoughts
            ),
            wall_s=round(wall_s, 2),
        )
        return self.usage.add(call)
