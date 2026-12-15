"""Rendering a finished recording as Markdown, JSON or SRT.

Everything is rendered from SQLite rather than from the engine's own
`transcript.md`, so a name assigned in the UI shows up in the download
immediately — without re-running (and re-paying for) the engine.
"""

from __future__ import annotations

import json
from typing import Any

from . import recordings


def hms(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total = int(seconds)
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def srt_time(seconds: float) -> str:
    """`HH:MM:SS,mmm`. Rounded as whole milliseconds, never as seconds plus a
    fraction: 0.9996 s has to become `00:00:01,000`, not `00:00:00,1000`."""
    total_ms = int(round(max(0.0, seconds) * 1000))
    total, millis = divmod(total_ms, 1000)
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d},{millis:03d}"


def markdown(recording_id: str) -> str:
    record = recordings.get(recording_id) or {}
    rows = recordings.speakers(recording_id)
    lines = [
        f"# Transcript — {record.get('title') or record.get('filename', recording_id)}",
        "",
        f"- Source ID: `{record.get('source_id')}`" if record.get("source_id") else None,
        f"- Source: {record.get('source_url')}" if record.get("source_url") else None,
        f"- Recorded: {record.get('recorded_at')}" if record.get("recorded_at") else None,
        f"- Engine: `{record.get('engine')}` — ASR: {record.get('asr_engine')}",
        f"- Language: `{record.get('language')}`",
        f"- Duration: {hms(record.get('duration_s') or 0)}",
        f"- Words: {record.get('word_count') or 0}",
        "",
        "## Speakers",
        "",
        "| Speaker | Name | How | Score | Speech | Turns |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    lines = [line for line in lines if line is not None]
    for speaker in rows:
        score = f"{speaker['score']:.3f}" if speaker["score"] is not None else "-"
        lines.append(
            f"| {speaker['speaker_id']} | {speaker['display_name']} | {speaker['decision']} |"
            f" {score} | {speaker['speech_seconds']:.0f} s | {speaker['turn_count']} |"
        )
    lines += ["", "## Turns", ""]
    for segment in recordings.transcript(recording_id):
        lines.append(f"**[{hms(segment['start_s'])}] {segment['display_name']}:** {segment['text']}")
        lines.append("")
    return "\n".join(lines)


def as_json(recording_id: str) -> dict[str, Any]:
    record = recordings.get(recording_id) or {}
    return {
        "id": recording_id,
        "filename": record.get("filename"),
        "title": record.get("title"),
        "sourceId": record.get("source_id"),
        "sourceTitle": record.get("source_title"),
        "sourceUrl": record.get("source_url"),
        "recordedAt": record.get("recorded_at"),
        "engine": record.get("engine"),
        "language": record.get("language"),
        "asrEngine": record.get("asr_engine"),
        "durationSeconds": record.get("duration_s"),
        "wordCount": record.get("word_count"),
        "costUsd": record.get("cost_usd"),
        "speakers": [
            {
                "speakerId": s["speaker_id"],
                "displayName": s["display_name"],
                "decision": s["decision"],
                "personName": s["person_name"],
                "score": s["score"],
                "speechSeconds": s["speech_seconds"],
                "turnCount": s["turn_count"],
                "resolution": s["resolution"],
                "allScores": s["all_scores"],
            }
            for s in recordings.speakers(recording_id)
        ],
        "turns": [
            {
                "speakerId": s["speaker_id"],
                "displayName": s["display_name"],
                "start": s["start_s"],
                "end": s["end_s"],
                "text": s["text"],
            }
            for s in recordings.transcript(recording_id)
        ],
    }


SRT_MAX_SECONDS = 7.0
SRT_MAX_CHARS = 110


def _split_cue(segment: dict[str, Any]) -> list[tuple[float, float, str]]:
    """Chop a long speaker turn into subtitle-sized cues.

    Turns run for a minute or more, which is unusable as a subtitle track. The
    text is split on word boundaries and the timing shared out in proportion to
    the characters in each piece — the engines give per-turn times, not
    per-word, so this is an even spread rather than a false precision.
    """
    text = segment["text"].strip()
    start, end = float(segment["start_s"]), float(segment["end_s"])
    span = max(0.001, end - start)
    if not text:
        return []
    if span <= SRT_MAX_SECONDS and len(text) <= SRT_MAX_CHARS:
        return [(start, end, text)]
    # Aim for one cue per SRT_MAX_SECONDS, but never below SRT_MAX_CHARS of text.
    wanted_cues = max(1, int(span // SRT_MAX_SECONDS))
    target = max(SRT_MAX_CHARS, -(-len(text) // wanted_cues))
    chunks: list[str] = []
    current = ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > target:
            chunks.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        chunks.append(current)
    total = sum(len(c) for c in chunks) or 1
    cues: list[tuple[float, float, str]] = []
    cursor = start
    for chunk in chunks:
        length = span * len(chunk) / total
        cues.append((cursor, min(end, cursor + length), chunk))
        cursor += length
    return cues


def srt(recording_id: str) -> str:
    blocks = []
    index = 0
    for segment in recordings.transcript(recording_id):
        for start, end, text in _split_cue(segment):
            index += 1
            blocks.append(
                f"{index}\n{srt_time(start)} --> {srt_time(end)}\n"
                f"{segment['display_name']}: {text}\n"
            )
    return "\n".join(blocks)


def render(recording_id: str, fmt: str) -> tuple[str, str]:
    """Returns (body, media type) for md | json | srt."""
    if fmt == "md":
        return markdown(recording_id), "text/markdown; charset=utf-8"
    if fmt == "json":
        return json.dumps(as_json(recording_id), indent=2, ensure_ascii=False), "application/json"
    if fmt == "srt":
        return srt(recording_id), "application/x-subrip; charset=utf-8"
    raise ValueError(f"unknown format {fmt!r}: use md, json or srt")
