"""Prompt and response-schema construction.

Two shapes are supported:

* **one-call** (default) - references and the meeting go into a single
  interaction that returns both the diarized transcript and the SPEAKER_XX ->
  name mapping. Cheapest, and the model can use what a person *says* ("this is
  Alice, I'll take that") as corroborating evidence.
* **two-stage** (`--two-stage`) - diarize first with no references in context,
  then identify in a second call. Slightly more expensive (the meeting audio is
  billed twice) but the transcript cannot be contaminated by reference text, and
  the two calls can use different models.
"""

from __future__ import annotations

LANGUAGE_NAMES = {
    "en": "English",
    "no": "Norwegian (Bokmal)",
}

SPEAKER_LABEL_RULE = (
    "Label speakers SPEAKER_00, SPEAKER_01, SPEAKER_02 ... in the order they first speak. "
    "Use the same label every time that voice returns. Never invent a new label for a voice "
    "you have already labelled, and never merge two different voices into one label."
)

SEGMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "speaker": {"type": "string", "description": "SPEAKER_00, SPEAKER_01, ..."},
        "start_s": {"type": "number", "description": "segment start, seconds from the beginning of the recording"},
        "end_s": {"type": "number", "description": "segment end, seconds"},
        "text": {"type": "string", "description": "verbatim words spoken in this segment"},
    },
    "required": ["speaker", "start_s", "end_s", "text"],
}

MAPPING_SCHEMA = {
    "type": "object",
    "properties": {
        "speaker": {"type": "string", "description": "the SPEAKER_XX label being resolved"},
        "name": {
            "type": "string",
            "description": "the exact name of the matching enrolled person, or the literal string 'unknown'",
        },
        "confidence": {
            "type": "number",
            "description": "0.0-1.0 confidence that this label is that person; use <0.5 when unsure",
        },
        "reason": {"type": "string", "description": "one short line of evidence for the decision"},
    },
    "required": ["speaker", "name", "confidence", "reason"],
}

DIARIZE_SCHEMA = {
    "type": "object",
    "properties": {"segments": {"type": "array", "items": SEGMENT_SCHEMA}},
    "required": ["segments"],
}

COMBINED_SCHEMA = {
    "type": "object",
    "properties": {
        "segments": {"type": "array", "items": SEGMENT_SCHEMA},
        "speakers": {"type": "array", "items": MAPPING_SCHEMA},
    },
    "required": ["segments", "speakers"],
}

IDENTIFY_SCHEMA = {
    "type": "object",
    "properties": {"speakers": {"type": "array", "items": MAPPING_SCHEMA}},
    "required": ["speakers"],
}

SYSTEM_INSTRUCTION = (
    "You are a careful audio analyst producing meeting transcripts. You listen to the audio itself - "
    "voice timbre, pitch, accent, speaking rate - and you never guess. When evidence is weak you say so "
    "with a low confidence score rather than producing a confident answer. You always reply with JSON that "
    "matches the requested schema and with nothing else."
)


def _language_clause(language: str) -> str:
    name = LANGUAGE_NAMES.get(language, language)
    return (
        f"The recording is spoken in {name}. Transcribe it verbatim in {name}. "
        f"Do not translate it into any other language, and do not try to detect the language yourself - "
        f"it has already been set by the user."
    )


def diarize_prompt(language: str, duration_s: float) -> str:
    return f"""Produce a diarized transcript of the meeting recording above.

{_language_clause(language)}

{SPEAKER_LABEL_RULE}

Rules:
- One entry per continuous turn by one speaker. Start a new entry whenever the speaker changes.
- `start_s` and `end_s` are seconds from the start of the recording (floats). The recording is
  {duration_s:.1f} seconds long, so no timestamp may exceed {duration_s:.1f}.
- Transcribe what is actually said, including names people use for each other. Do not summarise,
  do not add commentary, do not add speaker names - only SPEAKER_XX labels at this stage.
- Cover the whole recording end to end; do not stop early.

Return JSON only."""


def reference_intro(person_count: int, sample_count: int) -> str:
    return (
        f"Below are {sample_count} short reference recordings from {person_count} known people. "
        f"Each reference is introduced by a line naming the person. Listen to each one and build a "
        f"mental model of that person's voice. The reference recordings are NOT part of the meeting - "
        f"never transcribe them and never include their words in the transcript."
    )


def reference_label(name: str, index: int, total: int) -> str:
    return f"Reference voice: {name} (sample {index} of {total} for this person)"


def identify_prompt(names: list[str], *, have_transcript: bool) -> str:
    roster = "\n".join(f"  - {n}" for n in names)
    where = (
        "the diarized transcript above"
        if have_transcript
        else "the meeting recording above"
    )
    return f"""Now decide who each SPEAKER_XX label in {where} is.

The enrolled people, and the only names you may output, are:
{roster}

Method - follow it in order:
1. For each SPEAKER_XX, compare its voice against every reference voice: timbre, pitch range,
   accent and speaking rate. Acoustic similarity is the primary evidence.
2. Only then consider what is said. Someone being addressed by name, or introducing themselves,
   is supporting evidence - but it can never override a clear acoustic mismatch, and on its own
   (with no acoustic match) it is weak.
3. Two different SPEAKER_XX labels must not be given the same name. If two labels both seem to
   match one person, give the name to the better match and 'unknown' to the other.
4. If no reference voice is a good match, output the literal name "unknown". A missing name is
   much better than a wrong one - most meetings contain people who were never enrolled.

Confidence calibration:
  0.90-1.00  unmistakable voice match
  0.70-0.89  clear match, small doubt
  0.50-0.69  plausible but I would want a human to check
  below 0.50 weak - output "unknown" instead of a name

Output one entry for every SPEAKER_XX label that appears, and no entries for anything else.
`reason` is one short line, e.g. "matches Alice: same low pitch and British accent, and Ben
addresses her by name at 01:12".

Return JSON only."""


def combined_prompt(language: str, duration_s: float, names: list[str]) -> str:
    return (
        diarize_prompt(language, duration_s).replace("Return JSON only.", "").rstrip()
        + "\n\nTHEN, as a second task in the same reply:\n\n"
        + identify_prompt(names, have_transcript=False)
    )
