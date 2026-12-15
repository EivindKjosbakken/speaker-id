"""transcript.md and result.json, mirroring `local/`'s output shape."""

from __future__ import annotations

from typing import Any

from .turns import Turn


def hms(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def transcript_markdown(result: dict[str, Any], turns: list[Turn], names: dict[str, str]) -> str:
    out = ["# Transcript", ""]
    out.append(f"- Source: `{result['input']}`")
    out.append(f"- Duration: {hms(result['audioDurationSeconds'])}")
    out.append(f"- Language hint: `{result['language']}` — ASR/diarization: {result['asrEngine']}")
    out.append(f"- Speaker identification: {result['idEngine']} — {result['embeddingModel']}")
    out.append("")
    out.append("## Speakers")
    out.append("")
    for sp in sorted(result["speakers"], key=lambda s: -s["speechSeconds"]):
        name = sp.get("personName") or "unknown"
        score = f"{sp['score']:.3f}" if sp.get("score") is not None else "-"
        out.append(
            f"- **{sp['speaker']}** → {name} ({sp['decision']}, score {score}, "
            f"{sp['speechSeconds']:.1f} s / {sp['speechShare'] * 100:.1f}% over {sp['turnCount']} turns)"
        )
    out.append("")
    out.append("## Turns")
    out.append("")
    for turn in turns:
        out.append(f"**[{hms(turn.start_s)}] {names.get(turn.speaker, turn.speaker)}:** {turn.text}")
        out.append("")
    return "\n".join(out) + "\n"
