"""speakerid-gemini command line."""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import pricing
from .config import DEFAULT_ENV_FILE, CredentialError, load_credentials
from .people import PeopleDB, PeopleError
from .pipeline import (
    MAX_REFERENCE_PEOPLE,
    MAX_SAMPLES_PER_PERSON,
    PipelineError,
    enroll_from_result,
    process,
)
from .report import print_summary, write_outputs

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Diarize a meeting with Gemini and put real names on the speakers, using short "
    "reference voice clips of the people you have enrolled.",
)
people_app = typer.Typer(no_args_is_help=True, help="Manage the enrolled-people database.")
app.add_typer(people_app, name="people")
console = Console()
err_console = Console(stderr=True)

DEFAULT_DB = Path("~/.speakerid/people").expanduser()


def _fail(message: str) -> None:
    err_console.print(f"[red]error:[/red] {message}")
    raise typer.Exit(code=1)


@app.command("process")
def process_cmd(  # noqa: PLR0913 - a CLI entry point legitimately has many flags
    audio: Path = typer.Argument(..., help="Audio or video file (anything ffmpeg can read)."),
    language: str = typer.Option(..., "--language", "-l", help="Spoken language: en or no. Not auto-detected."),
    db: Path = typer.Option(DEFAULT_DB, "--db", help="People database directory."),
    out: Path | None = typer.Option(None, "--out", "-o", help="Output directory (default: ./out/<stem>)."),
    label: list[str] = typer.Option(
        [],
        "--label",
        help="Enroll an unknown speaker's clip from a previous run: SPEAKER_00=Name. Repeatable. "
        "Enrollment happens before processing, so the name is already usable on this run.",
    ),
    label_from: Path | None = typer.Option(
        None,
        "--label-from",
        help="Run directory the --label clips are read from (default: --out, i.e. a re-run of the same file).",
    ),
    model: str = typer.Option(pricing.DEFAULT_MODEL, "--model", help="Model for transcription + identification."),
    identify_model: str | None = typer.Option(
        None, "--identify-model", help="Override the model used for the identification call (--two-stage only)."
    ),
    fallback_model: str = typer.Option(
        pricing.FALLBACK_MODEL,
        "--fallback-model",
        help="Model to retry on when the primary model's input filter returns content_blocked. "
        "Pass an empty string to disable the fallback.",
    ),
    min_confidence: float = typer.Option(
        0.0,
        "--min-confidence",
        help="Reject a name below this confidence and report the speaker as unknown. MEASURED CAVEAT: "
        "on our test set true matches scored 0.92-0.98 and false matches 0.80-0.95, so this does not "
        "cleanly separate them - see README.md.",
    ),
    two_stage: bool = typer.Option(
        False, "--two-stage", help="Diarize and identify in two separate calls instead of one combined call."
    ),
    codec: str = typer.Option("mp3", "--codec", help="Upload codec: mp3 (small) or flac (lossless)."),
    env_file: Path = typer.Option(DEFAULT_ENV_FILE, "--env-file", help="File holding GEMINI_API_KEY."),
) -> None:
    """Transcribe a recording, diarize it, and name the speakers it recognises."""
    language = language.lower()
    if language not in ("en", "no"):
        _fail("--language must be 'en' or 'no' (the prompt is language-specific; add more in prompts.py)")
    out_dir = Path(out).expanduser() if out else Path("out") / Path(audio).stem

    people_db = PeopleDB(db)
    clip_source_dir = Path(label_from).expanduser() if label_from else out_dir
    for pair in label:
        name_label, _, person_name = pair.partition("=")
        if not person_name:
            _fail(f"--label needs the form SPEAKER_00=Name, got {pair!r}")
        try:
            stored, clip = enroll_from_result(
                people_db, clip_source_dir, name_label.strip(), person_name.strip(), source=str(audio)
            )
        except (PipelineError, PeopleError) as exc:
            _fail(str(exc))
        console.print(f"[green]enrolled[/green] {stored} from {clip}")

    try:
        credentials = load_credentials(env_file)
    except CredentialError as exc:
        _fail(str(exc))
    console.print(f"[dim]api key from {credentials.source}[/dim]")

    try:
        result = process(
            Path(audio),
            language=language,
            db_root=db,
            out_dir=out_dir,
            credentials=credentials,
            model=model,
            identify_model=identify_model,
            fallback_model=fallback_model or None,
            min_confidence=min_confidence,
            two_stage=two_stage,
            codec=codec,
        )
    except (PipelineError, RuntimeError) as exc:
        _fail(str(exc))

    md_path, json_path = write_outputs(result)
    print_summary(result, console)
    console.print(f"[dim]{md_path}[/dim]")
    console.print(f"[dim]{json_path}[/dim]")


@people_app.command("list")
def people_list(db: Path = typer.Option(DEFAULT_DB, "--db")) -> None:
    """Show everyone enrolled and how many reference samples each has."""
    people_db = PeopleDB(db)
    if not people_db.people:
        console.print(f"no people enrolled in {people_db.root}")
        return
    table = Table(title=str(people_db.root))
    table.add_column("Name")
    table.add_column("id")
    table.add_column("Samples", justify="right")
    table.add_column("Seconds used as reference", justify="right")
    for person in people_db.people:
        used = person.samples[:MAX_SAMPLES_PER_PERSON]
        seconds = sum(s.get("duration_s") or 0 for s in used)
        table.add_row(person.name, person.id, str(len(person.samples)), f"{seconds:.0f}")
    console.print(table)
    console.print(
        f"[dim]reference budget per run: <= {MAX_REFERENCE_PEOPLE} people x "
        f"{MAX_SAMPLES_PER_PERSON} samples[/dim]"
    )


@people_app.command("rename")
def people_rename(old: str, new: str, db: Path = typer.Option(DEFAULT_DB, "--db")) -> None:
    """Rename an enrolled person, keeping their samples."""
    try:
        person = PeopleDB(db).rename(old, new)
    except PeopleError as exc:
        _fail(str(exc))
    console.print(f"[green]renamed[/green] {old} -> {person.name}")


@people_app.command("merge")
def people_merge(source: str, target: str, db: Path = typer.Option(DEFAULT_DB, "--db")) -> None:
    """Move SOURCE's samples into TARGET and delete SOURCE (for accidental duplicates)."""
    try:
        person = PeopleDB(db).merge(source, target)
    except PeopleError as exc:
        _fail(str(exc))
    console.print(f"[green]merged[/green] {source} into {person.name} ({len(person.samples)} samples)")


@people_app.command("delete")
def people_delete(
    name: str,
    db: Path = typer.Option(DEFAULT_DB, "--db"),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
) -> None:
    """Delete a person and all of their reference samples."""
    people_db = PeopleDB(db)
    try:
        person = people_db.require(name)
    except PeopleError as exc:
        _fail(str(exc))
    if not yes and not typer.confirm(f"delete {person.name} and {len(person.samples)} sample(s)?"):
        raise typer.Abort()
    console.print(f"[green]deleted[/green] {people_db.delete(name)}")


@people_app.command("add")
def people_add(
    name: str,
    clip: Path,
    db: Path = typer.Option(DEFAULT_DB, "--db"),
) -> None:
    """Enroll a person directly from an audio file (3-10 s of clean single-speaker speech)."""
    from .audio import duration_s

    try:
        length = duration_s(clip)
        person = PeopleDB(db).add_sample(name, clip, duration_s=length, source=str(clip))
    except (PeopleError, RuntimeError) as exc:
        _fail(str(exc))
    console.print(f"[green]enrolled[/green] {person.name} ({len(person.samples)} sample(s), {length:.1f}s clip)")


@app.command()
def models() -> None:
    """Show the models this tool knows prices for."""
    table = Table(title="Gemini audio models (USD / 1M tokens, ai.google.dev pricing 2026-09-18)")
    table.add_column("Model")
    table.add_column("Audio in", justify="right")
    table.add_column("Text in", justify="right")
    table.add_column("Out", justify="right")
    table.add_column("", justify="left")
    notes = {
        pricing.DEFAULT_MODEL: "default",
        pricing.CHEAP_MODEL: "cheapest usable",
        pricing.ACCURATE_MODEL: "most accurate",
        pricing.TRANSCRIBE_MODEL: "dedicated STT, real word timestamps",
    }
    for name, price in pricing.PRICES.items():
        table.add_row(name, f"${price.input_audio:.2f}", f"${price.input_text:.2f}", f"${price.output:.2f}", notes.get(name, ""))
    console.print(table)
    console.print(f"[dim]audio billing rate: {pricing.AUDIO_TOKENS_PER_SECOND:.0f} tokens per second of audio[/dim]")


def main() -> None:
    try:
        app()
    except KeyboardInterrupt:
        err_console.print("interrupted")
        sys.exit(130)


if __name__ == "__main__":
    main()
