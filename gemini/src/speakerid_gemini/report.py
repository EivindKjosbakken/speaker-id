"""Writing transcript.md / result.json and printing the console summary."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .pipeline import ProcessResult


def _hhmmss(seconds: float) -> str:
    seconds = max(0.0, seconds)
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def write_outputs(result: ProcessResult) -> tuple[Path, Path]:
    out_dir = result.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "result.json"
    json_path.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        f"# Transcript - {result.source.name}",
        "",
        f"- Language: `{result.language}`",
        f"- Duration: {_hhmmss(result.duration_s)}",
        f"- Model: `{result.models['transcribe']}` (mode: {result.mode})",
        "",
        "## Speakers",
        "",
        "| Label | Name | Confidence | Talk time | Turns |",
        "| --- | --- | --- | --- | --- |",
    ]
    for speaker in result.speakers:
        confidence = f"{speaker.confidence:.2f}" if speaker.confidence is not None else "-"
        name = speaker.name or "_unknown_"
        lines.append(
            f"| {speaker.label} | {name} | {confidence} | {_hhmmss(speaker.talk_time_s)} | {speaker.turns} |"
        )
    lines += ["", "## Transcript", ""]
    by_label = {s.label: s for s in result.speakers}
    for segment in result.segments:
        who = by_label[segment["speaker"]].display
        lines.append(f"**[{_hhmmss(segment['start_s'])} - {_hhmmss(segment['end_s'])}] {who}:** {segment['text']}")
        lines.append("")
    if result.warnings:
        lines += ["## Warnings", ""] + [f"- {w}" for w in result.warnings] + [""]

    md_path = out_dir / "transcript.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path


def print_summary(result: ProcessResult, console: Console) -> None:
    table = Table(title=f"{result.source.name}  -  {_hhmmss(result.duration_s)}  -  {result.mode}")
    table.add_column("Label")
    table.add_column("Name")
    table.add_column("Conf", justify="right")
    table.add_column("Talk", justify="right")
    table.add_column("Share", justify="right")
    table.add_column("Why", overflow="fold")
    total_talk = sum(s.talk_time_s for s in result.speakers) or 1.0
    for speaker in result.speakers:
        table.add_row(
            speaker.label,
            f"[green]{speaker.name}[/green]" if speaker.name else "[yellow]unknown[/yellow]",
            f"{speaker.confidence:.2f}" if speaker.confidence is not None else "-",
            _hhmmss(speaker.talk_time_s),
            f"{100 * speaker.talk_time_s / total_talk:.0f}%",
            speaker.reason or "",
        )
    console.print(table)

    usage = result.usage
    cost = usage.get("total_cost_usd")
    per_min = (
        f"  (${cost / (result.duration_s / 60):.5f} / audio-minute)" if cost and result.duration_s else ""
    )
    console.print(
        f"[dim]tokens: {usage['total_audio_tokens']} audio + "
        f"{usage['total_input_tokens'] - usage['total_audio_tokens']} text in, "
        f"{usage['total_output_tokens']} out ({usage['total_thought_tokens']} thinking) | "
        f"est. cost: {'$%.5f' % cost if cost is not None else 'unknown'}{per_min} | "
        f"ffmpeg {result.timing['ffmpeg_s']}s, upload {result.timing['upload_s']}s, "
        f"model {result.timing['model_s']}s, total {result.timing['total_s']}s[/dim]"
    )

    for speaker in result.speakers:
        if speaker.name is None and speaker.clip:
            console.print(
                f"[yellow]UNKNOWN {speaker.label}[/yellow] - listen: {speaker.clip} - "
                f"label with --label {speaker.label}=Name"
            )
    for warning in result.warnings:
        console.print(f"[yellow]warning:[/yellow] {warning}")
