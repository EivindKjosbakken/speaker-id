"""Group Soniox speaker-tagged tokens into speaker turns.

Soniox returns one token per sub-word with `speaker` ("1", "2", ...),
`start_ms`, `end_ms` and `language`. Tokens are folded into a turn until the
speaker changes or a silence longer than `gap_ms` appears — the same rule the
production script uses to render its transcripts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

GAP_MS = 2_000


@dataclass
class Turn:
    speaker: str  # display id, SPEAKER_00 ...
    soniox_speaker: str  # raw Soniox label, "1" ...
    start_s: float
    end_s: float
    text: str
    languages: list[str] = field(default_factory=list)
    word_count: int = 0
    name: str | None = None  # resolved person name, once identification has run

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def as_dict(self) -> dict[str, Any]:
        return {
            "speaker": self.speaker,
            "name": self.name,
            "sonioxSpeaker": self.soniox_speaker,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "text": self.text.strip(),
            "languages": self.languages,
            "wordCount": self.word_count,
        }


def display_ids(tokens: Iterable[dict[str, Any]]) -> dict[str, str]:
    """Map raw Soniox speaker labels to SPEAKER_00.. in order of first appearance."""
    order: list[str] = []
    for token in tokens:
        spk = token.get("speaker")
        if spk and spk not in order:
            order.append(spk)
    return {spk: f"SPEAKER_{i:02d}" for i, spk in enumerate(order)}


def group(tokens: list[dict[str, Any]], gap_ms: int = GAP_MS) -> list[Turn]:
    ids = display_ids(tokens)
    turns: list[Turn] = []
    for token in tokens:
        text = str(token.get("text") or "")
        if not text.strip():
            # Keep intra-turn spacing but never open a turn on whitespace alone.
            if turns and text:
                turns[-1].text += text
            continue
        raw = token.get("speaker") or "unknown"
        speaker = ids.get(raw, "SPEAKER_UNK")
        start = float(token.get("start_ms") or 0) / 1000.0
        end = float(token.get("end_ms") or token.get("start_ms") or 0) / 1000.0
        lang = token.get("language")
        last = turns[-1] if turns else None
        if last is None or last.soniox_speaker != raw or (start * 1000 - last.end_s * 1000) > gap_ms:
            turns.append(
                Turn(
                    speaker=speaker,
                    soniox_speaker=raw,
                    start_s=start,
                    end_s=end,
                    text=text.lstrip(),
                    languages=[lang] if lang else [],
                )
            )
        else:
            last.text += text
            last.end_s = end
            if lang and lang not in last.languages:
                last.languages.append(lang)
    for turn in turns:
        turn.text = turn.text.strip()
        turn.word_count = len(turn.text.split())
    return [t for t in turns if t.text]


def speaker_stats(turns: list[Turn]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    total = sum(t.duration_s for t in turns) or 1.0
    for turn in turns:
        entry = stats.setdefault(
            turn.speaker,
            {
                "speaker": turn.speaker,
                "sonioxSpeaker": turn.soniox_speaker,
                "turnCount": 0,
                "speechSeconds": 0.0,
                "wordCount": 0,
                "languages": [],
            },
        )
        entry["turnCount"] += 1
        entry["speechSeconds"] += turn.duration_s
        entry["wordCount"] += turn.word_count
        for lang in turn.languages:
            if lang not in entry["languages"]:
                entry["languages"].append(lang)
    for entry in stats.values():
        entry["speechSeconds"] = round(entry["speechSeconds"], 1)
        entry["speechShare"] = round(entry["speechSeconds"] / total, 4)
    return stats


def enrolment_spans(
    turns: list[Turn],
    speaker: str,
    *,
    min_turn_s: float = 2.0,
    budget_s: float = 60.0,
) -> list[tuple[float, float]]:
    """Pick up to `budget_s` of that speaker's cleanest audio.

    "Cleanest" here means longest: a long uninterrupted Soniox turn is the least
    likely to contain another voice or a mid-word boundary. Spans come back in
    chronological order so the concatenation stays natural speech.
    """
    mine = [t for t in turns if t.speaker == speaker and t.duration_s >= min_turn_s]
    mine.sort(key=lambda t: t.duration_s, reverse=True)
    picked: list[Turn] = []
    total = 0.0
    for turn in mine:
        if total >= budget_s:
            break
        picked.append(turn)
        total += turn.duration_s
    if not picked:
        # Fall back to whatever exists, shortest-turn speakers included.
        picked = sorted(
            (t for t in turns if t.speaker == speaker),
            key=lambda t: t.duration_s,
            reverse=True,
        )[:20]
    picked.sort(key=lambda t: t.start_s)
    spans: list[tuple[float, float]] = []
    remaining = budget_s
    for turn in picked:
        if remaining <= 0:
            break
        take = min(turn.duration_s, remaining)
        spans.append((turn.start_s, turn.start_s + take))
        remaining -= take
    return spans
