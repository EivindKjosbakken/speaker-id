"""The `process` pipeline: audio -> diarized transcript -> named speakers."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import pricing, prompts
from .audio import cut_clip, duration_s, to_upload_audio
from .config import Credentials
from .gemini_api import GeminiAudioClient
from .people import MAX_SAMPLE_S, MIN_SAMPLE_S, PeopleDB

# Reference budget. Every reference second is billed on every run, and a long
# reference block also dilutes the model's attention, so both ends are capped.
MAX_REFERENCE_PEOPLE = 10
MAX_SAMPLES_PER_PERSON = 2

UNKNOWN_CLIP_MIN_S = 3.0
UNKNOWN_CLIP_MAX_S = 10.0


class PipelineError(RuntimeError):
    pass


@dataclass
class Speaker:
    label: str
    name: str | None = None
    confidence: float | None = None
    reason: str | None = None
    talk_time_s: float = 0.0
    turns: int = 0
    clip: str | None = None

    @property
    def display(self) -> str:
        return self.name or self.label

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "name": self.name,
            "identified": self.name is not None,
            "confidence": self.confidence,
            "reason": self.reason,
            "talk_time_s": round(self.talk_time_s, 2),
            "turns": self.turns,
            "clip": self.clip,
        }


@dataclass
class ProcessResult:
    source: Path
    language: str
    duration_s: float
    segments: list[dict]
    speakers: list[Speaker]
    references: list[dict]
    usage: dict
    timing: dict
    models: dict
    mode: str
    out_dir: Path
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        turns = [
            {
                "speaker": s["speaker"],
                "name": s.get("name"),
                "start_s": s["start_s"],
                "end_s": s["end_s"],
                "text": s["text"],
            }
            for s in self.segments
        ]
        return {
            "schema_version": 1,
            "generator": "speakerid-gemini",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": {
                "path": str(self.source),
                "duration_s": round(self.duration_s, 2),
                "language": self.language,
            },
            "models": self.models,
            "mode": self.mode,
            # `segments` is this tool's name; `turns` is the same list under the
            # local (FluidAudio) variant's name, so compare.py can read either.
            "segments": turns,
            "turns": turns,
            "speakers": [s.to_dict() for s in self.speakers],
            "references": self.references,
            "usage": self.usage,
            "cost": {
                "total_usd": self.usage.get("total_cost_usd"),
                "usd_per_audio_minute": (
                    round(self.usage["total_cost_usd"] / (self.duration_s / 60), 6)
                    if self.usage.get("total_cost_usd") and self.duration_s
                    else None
                ),
                "source": "local price table, ai.google.dev/gemini-api/docs/pricing as of 2026-09-18",
            },
            "timing_s": self.timing,
            "warnings": self.warnings,
        }


def _normalise_label(raw: str) -> str:
    """Accept SPEAKER_00 / speaker 1 / spk_2 / S1 and normalise to SPEAKER_NN."""
    if not raw:
        return "SPEAKER_??"
    match = re.search(r"(\d+)", raw)
    if match:
        return f"SPEAKER_{int(match.group(1)):02d}"
    return raw.strip().upper().replace(" ", "_")


def _clean_segments(raw_segments: list[dict], total_duration: float) -> tuple[list[dict], list[str]]:
    warnings: list[str] = []
    cleaned: list[dict] = []
    clamped = 0
    for item in raw_segments:
        try:
            start = float(item.get("start_s", 0) or 0)
            end = float(item.get("end_s", 0) or 0)
        except (TypeError, ValueError):
            warnings.append(f"dropped a segment with unparseable timestamps: {item!r:.120}")
            continue
        text = (item.get("text") or "").strip()
        if not text:
            continue
        if end > total_duration + 1.0 or start > total_duration:
            clamped += 1
        start = min(max(0.0, start), total_duration)
        end = min(max(start, end), total_duration)
        cleaned.append(
            {"speaker": _normalise_label(str(item.get("speaker", ""))), "start_s": round(start, 2),
             "end_s": round(end, 2), "text": text}
        )
    cleaned.sort(key=lambda s: (s["start_s"], s["end_s"]))
    if clamped:
        warnings.append(
            f"{clamped} segment timestamp(s) ran past the end of the {total_duration:.1f}s recording "
            "and were clamped - LLM timestamps are approximate"
        )
    return cleaned, warnings


def _reference_parts(db: PeopleDB, client: GeminiAudioClient) -> tuple[list[dict], list[str], list[dict]]:
    """Build the reference-audio prefix. Returns (parts, names, manifest)."""
    enrolled = db.enrolled()[:MAX_REFERENCE_PEOPLE]
    if not enrolled:
        return [], [], []
    manifest: list[dict] = []
    chosen: list[tuple[str, list[Path]]] = []
    for person in enrolled:
        paths = [p for p in db.sample_paths(person) if p.is_file()][:MAX_SAMPLES_PER_PERSON]
        if not paths:
            continue
        chosen.append((person.name, paths))
        manifest.append({"name": person.name, "samples": [str(p.relative_to(db.root)) for p in paths]})
    if not chosen:
        return [], [], []

    total_samples = sum(len(p) for _, p in chosen)
    parts: list[dict] = [{"type": "text", "text": prompts.reference_intro(len(chosen), total_samples)}]
    for name, paths in chosen:
        for index, path in enumerate(paths, start=1):
            parts.append({"type": "text", "text": prompts.reference_label(name, index, len(paths))})
            parts.append(client.audio_part(path))
    names = [name for name, _ in chosen]
    return parts, names, manifest


def _longest_turn(segments: list[dict], label: str) -> dict | None:
    candidates = [s for s in segments if s["speaker"] == label]
    if not candidates:
        return None
    return max(candidates, key=lambda s: s["end_s"] - s["start_s"])


def process(
    audio_path: Path,
    *,
    language: str,
    db_root: Path,
    out_dir: Path,
    credentials: Credentials,
    model: str,
    identify_model: str | None = None,
    fallback_model: str | None = pricing.FALLBACK_MODEL,
    min_confidence: float = 0.0,
    two_stage: bool = False,
    codec: str = "mp3",
    keep_intermediate: bool = False,
) -> ProcessResult:
    audio_path = Path(audio_path).expanduser()
    if not audio_path.is_file():
        raise PipelineError(f"input not found: {audio_path}")
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    timing: dict[str, float] = {}
    t0 = time.monotonic()

    # ------------------------------------------------------------- transcode
    stage = time.monotonic()
    work_dir = out_dir / "work"
    prepared = to_upload_audio(audio_path, work_dir / f"input.{codec}", codec=codec)
    total_duration = duration_s(prepared)
    timing["ffmpeg_s"] = round(time.monotonic() - stage, 2)

    db = PeopleDB(db_root)
    client = GeminiAudioClient(credentials)
    identify_model = identify_model or model
    warnings: list[str] = []

    try:
        # ---------------------------------------------------------- references
        stage = time.monotonic()
        ref_parts, ref_names, ref_manifest = _reference_parts(db, client)
        meeting_part = client.audio_part(prepared)
        timing["upload_s"] = round(time.monotonic() - stage, 2)

        if len(db.enrolled()) > MAX_REFERENCE_PEOPLE:
            warnings.append(
                f"{len(db.enrolled())} people are enrolled but only the first {MAX_REFERENCE_PEOPLE} "
                "were sent as references (cap)"
            )

        # ------------------------------------------------------------- model
        if ref_names and not two_stage:
            mode = "one-call"
            parts = [
                *ref_parts,
                {"type": "text", "text": "=== END OF REFERENCES. THE MEETING RECORDING FOLLOWS. ==="},
                meeting_part,
                {"type": "text", "text": prompts.combined_prompt(language, total_duration, ref_names)},
            ]
            payload, _ = client.structured_call(
                stage="diarize+identify",
                model=model,
                parts=parts,
                schema=prompts.COMBINED_SCHEMA,
                system_instruction=prompts.SYSTEM_INSTRUCTION,
                fallback_model=fallback_model,
            )
            raw_segments = payload.get("segments", [])
            raw_mapping = payload.get("speakers", [])
        else:
            mode = "two-stage" if ref_names else "diarize-only"
            payload, _ = client.structured_call(
                stage="diarize",
                model=model,
                parts=[meeting_part, {"type": "text", "text": prompts.diarize_prompt(language, total_duration)}],
                schema=prompts.DIARIZE_SCHEMA,
                system_instruction=prompts.SYSTEM_INSTRUCTION,
                fallback_model=fallback_model,
            )
            raw_segments = payload.get("segments", [])
            raw_mapping = []
            if ref_names:
                transcript_preview = "\n".join(
                    f"[{s.get('start_s', 0):.1f}-{s.get('end_s', 0):.1f}] "
                    f"{_normalise_label(str(s.get('speaker', '')))}: {s.get('text', '')}"
                    for s in raw_segments
                )
                id_payload, _ = client.structured_call(
                    stage="identify",
                    model=identify_model,
                    parts=[
                        *ref_parts,
                        {"type": "text", "text": "=== END OF REFERENCES. THE MEETING RECORDING FOLLOWS. ==="},
                        meeting_part,
                        {"type": "text", "text": "Diarized transcript of that meeting:\n\n" + transcript_preview},
                        {"type": "text", "text": prompts.identify_prompt(ref_names, have_transcript=True)},
                    ],
                    schema=prompts.IDENTIFY_SCHEMA,
                    system_instruction=prompts.SYSTEM_INSTRUCTION,
                    fallback_model=fallback_model,
                )
                raw_mapping = id_payload.get("speakers", [])
        timing["model_s"] = round(sum(c.wall_s for c in client.usage.calls), 2)
        warnings.extend(client.retry_notes)

        segments, seg_warnings = _clean_segments(raw_segments, total_duration)
        warnings.extend(seg_warnings)
        if not segments:
            raise PipelineError("the model returned no usable segments")

        # ------------------------------------------------------- speaker table
        speakers: dict[str, Speaker] = {}
        for segment in segments:
            speaker = speakers.setdefault(segment["speaker"], Speaker(label=segment["speaker"]))
            speaker.talk_time_s += max(0.0, segment["end_s"] - segment["start_s"])
            speaker.turns += 1

        valid_names = {n.lower(): n for n in ref_names}
        taken: set[str] = set()
        for entry in raw_mapping:
            label = _normalise_label(str(entry.get("speaker", "")))
            speaker = speakers.get(label)
            if speaker is None:
                continue
            raw_name = str(entry.get("name", "") or "").strip()
            try:
                confidence = float(entry.get("confidence", 0) or 0)
            except (TypeError, ValueError):
                confidence = 0.0
            speaker.confidence = round(confidence, 3)
            speaker.reason = (entry.get("reason") or "").strip() or None
            canonical = valid_names.get(raw_name.lower())
            if raw_name.lower() in ("", "unknown", "ukjent", "none"):
                continue
            if confidence < min_confidence:
                warnings.append(
                    f"{label}: {raw_name} rejected, confidence {confidence:.2f} < --min-confidence {min_confidence:.2f}"
                )
                continue
            if canonical is None:
                warnings.append(f"{label}: model returned name {raw_name!r}, which is not enrolled - treated as unknown")
                continue
            if canonical in taken:
                warnings.append(f"{label}: {canonical} was already assigned to another label - treated as unknown")
                continue
            taken.add(canonical)
            speaker.name = canonical

        for segment in segments:
            segment["name"] = speakers[segment["speaker"]].name

        # ------------------------------------------------ unknown-speaker clips
        stage = time.monotonic()
        clips_dir = out_dir / "clips"
        for speaker in speakers.values():
            if speaker.name:
                continue
            turn = _longest_turn(segments, speaker.label)
            if turn is None:
                continue
            length = min(UNKNOWN_CLIP_MAX_S, max(UNKNOWN_CLIP_MIN_S, turn["end_s"] - turn["start_s"]))
            start = min(turn["start_s"], max(0.0, total_duration - length))
            dest = clips_dir / f"{speaker.label}.wav"
            cut_clip(prepared, start, start + length, dest)
            speaker.clip = str(dest)
        timing["clips_s"] = round(time.monotonic() - stage, 2)

        ordered = sorted(speakers.values(), key=lambda s: s.label)
        timing["total_s"] = round(time.monotonic() - t0, 2)

        result = ProcessResult(
            source=audio_path,
            language=language,
            duration_s=total_duration,
            segments=segments,
            speakers=ordered,
            references=ref_manifest,
            usage=client.usage.to_dict(),
            timing=timing,
            models={
                "transcribe": model,
                "identify": identify_model if ref_names else None,
                "fallback": fallback_model,
                "actually_used": sorted({c.model for c in client.usage.calls}),
            },
            mode=mode,
            out_dir=out_dir,
            warnings=warnings,
        )
        return result
    finally:
        client.cleanup_uploads()
        if not keep_intermediate:
            # keep the prepared audio: unknown-speaker clips were cut from it and
            # `--label` re-cuts from it, so removing it would break enrollment.
            pass


def enroll_from_result(
    db: PeopleDB, result_dir: Path, label: str, name: str, *, source: str | None = None
) -> tuple[str, Path]:
    """Store the clip a previous run wrote for `label` as an enrollment sample for `name`."""
    clip = Path(result_dir) / "clips" / f"{label}.wav"
    if not clip.is_file():
        raise PipelineError(
            f"no clip for {label} at {clip}. Run `process` first - clips are only written for "
            "speakers the model could not identify."
        )
    length = duration_s(clip)
    if length < MIN_SAMPLE_S:
        raise PipelineError(f"{clip} is only {length:.1f}s; enrollment samples should be {MIN_SAMPLE_S}-{MAX_SAMPLE_S}s")
    person = db.add_sample(name, clip, duration_s=length, source=source)
    return person.name, clip
