"""Model catalogue and cost estimation.

Prices are USD per 1M tokens, Standard paid tier, transcribed from
https://ai.google.dev/gemini-api/docs/pricing on 2026-09-18. They are a local
copy - the API does not expose prices - so re-check the page before quoting a
number to anyone. Audio is billed as input tokens; measured rate on
gemini-3.8-flash is 25 audio tokens per second of audio (1500/minute).
"""

from __future__ import annotations

from dataclasses import dataclass

AUDIO_TOKENS_PER_SECOND = 25.0

# The default pair. Flash is the cheap workhorse; Pro is the accuracy option.
DEFAULT_MODEL = "gemini-3.8-flash"
CHEAP_MODEL = "gemini-3.5-flash-lite"
ACCURATE_MODEL = "gemini-3.1-pro-preview"
TRANSCRIBE_MODEL = "gemini-3.5-transcribe"
# Used automatically when the default model's input filter false-positives.
FALLBACK_MODEL = "gemini-3.5-flash"


@dataclass(frozen=True)
class Price:
    input_text: float
    input_audio: float
    output: float


PRICES: dict[str, Price] = {
    "gemini-3.8-flash": Price(0.75, 0.75, 3.75),
    "gemini-3.7-flash": Price(0.75, 0.75, 3.75),
    "gemini-3.6-flash": Price(0.75, 0.75, 3.75),
    "gemini-3.5-flash": Price(1.50, 1.50, 9.00),
    "gemini-3.5-flash-lite": Price(0.30, 0.30, 2.50),
    "gemini-3.1-pro-preview": Price(2.00, 2.00, 12.00),
    "gemini-2.5-pro": Price(1.25, 1.25, 10.00),
    "gemini-2.5-flash": Price(0.30, 1.00, 2.50),
    "gemini-2.5-flash-lite": Price(0.10, 0.30, 0.40),
    "gemini-3.5-transcribe": Price(2.00, 2.00, 12.00),
}


def price_for(model: str) -> Price | None:
    return PRICES.get(model.removeprefix("models/"))


def cost_usd(model: str, *, audio_tokens: int, text_tokens: int, output_tokens: int) -> float | None:
    """Estimated cost of one call. None when the model is not in the local table.

    Thought tokens are billed as output tokens and are already included in the
    output figure we pass in.
    """
    price = price_for(model)
    if price is None:
        return None
    return (
        audio_tokens * price.input_audio
        + text_tokens * price.input_text
        + output_tokens * price.output
    ) / 1_000_000
