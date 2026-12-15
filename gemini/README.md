# gemini — cloud speaker identification with the Gemini API

`speakerid-gemini` takes an audio or video file, asks Gemini for a diarized transcript in a
language you set, and then puts **real names** on the `SPEAKER_XX` labels by sending short
reference voice clips of the people you have enrolled in the same request.

It is the cloud counterpart to [`../local`](../local), which does the same job fully on-device
with FluidAudio embeddings. [`../compare/compare.py`](../compare/compare.py) runs both and prints
them side by side.

```sh
# one-time
cd gemini && uv python pin 3.12 && uv sync

# the key is read from the environment or from --env-file; it is never printed or committed
set -a; . ~/.config/speakerid/gemini.env; set +a

uv run speakerid-gemini process meeting.m4a --language no --db ~/.speakerid-gemini
```



---

## Model research (verified 2026-09-18)

Everything below was checked against the live docs and, where marked **measured**, against the
live API from this machine on 2026-09-18.

### Which model

| Role | Model | Why |
| --- | --- | --- |
| **primary (default)** | `gemini-3.8-flash` | newest Flash, cheapest of the capable tier at $0.75/1M in, $3.75/1M out, one flat price for audio and text. Diarized 3-speaker English audio perfectly in testing. |
| **automatic fallback** | `gemini-3.5-flash` | $1.50/$9.00. Used only when the primary returns `content_blocked` — see the defect below. |
| **cheap option** | `gemini-3.5-flash-lite` | $0.30/$2.50, all modalities. ~4× cheaper than the default. |
| **accuracy option** | `gemini-3.1-pro-preview` | $2.00 (≤200k) / $12.00. Thinks much harder (1000 thought tokens vs 0 on Flash for the same clip) but did not get the hard cases right. |
| **not used** | `gemini-3.5-transcribe` | dedicated STT: real word-level timestamps and `diarization_mode: "speaker"`, but it cannot take reference clips or reason about who someone is. Worth bolting on if you need accurate timings — see *Timestamps* below. |

`speakerid-gemini models` prints this table with prices.

### SDK

- **`google-genai`** (`from google import genai`), version 2.24.0 here. `google-generativeai` is
  deprecated and is not used.
- The current call surface is **`client.interactions.create(...)`**, not `generate_content` — the
  `generateContent` audio page is now labelled *Legacy*.
  <https://ai.google.dev/gemini-api/docs/interactions/audio>
- **Gotcha (measured):** structured output is
  `response_format={"type": "text", "mime_type": "application/json", "schema": {...}}`.
  The key is `schema`, not `schema_`/`response_schema`, and passing `response_mime_type` *without*
  `response_format` is a hard 400: `responseFormat must be set when responseMimeType is set.`

### Audio input

| | |
| --- | --- |
| Formats | wav, mp3, aiff, aac, ogg, flac, mpeg, m4a, l16, opus, alaw, mulaw, webm |
| Max length | **9.5 hours** per prompt |
| Inline limit | total request must stay under **20 MB**; this tool uploads via the Files API above 15 MB |
| Files API | required > 20 MB, uploads live 48 h; `client.files.upload(file=...)` then pass `{"type": "audio", "uri": ..., "mime_type": ...}` |
| Downsampling | Gemini downsamples to 16 kbps and merges multi-channel to mono itself, so this tool pre-converts to 16 kHz mono mp3 — it removes bytes, not information |
| Token rate | docs say 32 tokens/s; **measured 25 tokens/s** on gemini-3.8-flash (8.0 s clip → 200 audio tokens), matching the pricing page's "audio is counted at 25 tokens per second" |

Sources: <https://ai.google.dev/gemini-api/docs/audio>, <https://ai.google.dev/gemini-api/docs/pricing>

### Structured JSON with audio

Yes — `response_format` with a JSON schema works with audio parts. Every call this tool makes uses
one, and across ~40 calls the model never returned non-JSON. The schemas are in
[`prompts.py`](src/speakerid_gemini/prompts.py).

### Diarization and speaker identification

- **Diarization**: supported, but only as a *prompting* capability on the general models — you ask
  for speaker labels and get them. There is no diarization parameter on `gemini-3.8-flash`.
- `gemini-3.5-transcribe` *does* have a real one:
  `generation_config={"transcription_config": {"mode": {"type": "verbatim", "diarization_mode": "speaker", "timestamp_granularities": ["word"]}}}`,
  labels `spk_1`…, **max 8 speakers** (3+ "experimental"), audio capped at 1 h, or 30 min with
  diarization/word timestamps on. It cannot combine `custom_vocabulary` with either feature.
  <https://ai.google.dev/gemini-api/docs/transcribe>
- **Speaker identification from reference clips: there is no documented API feature for this
  anywhere in the Gemini docs.** What this tool does — attaching labelled reference recordings and
  asking the model to match — is a prompting technique, not a supported product capability. It is
  *not* a voice biometric, and it behaves like one only some of the time. See **Accuracy** below,
  which is the most important section in this README.

### Pricing (USD per 1M tokens, Standard tier, 2026-09-18)

| Model | Audio in | Text in | Out |
| --- | --- | --- | --- |
| gemini-3.8-flash | $0.75 | $0.75 | $3.75 |
| gemini-3.5-flash | $1.50 | $1.50 | $9.00 |
| gemini-3.5-flash-lite | $0.30 | $0.30 | $2.50 |
| gemini-3.1-pro-preview | $2.00 | $2.00 | $12.00 |
| gemini-2.5-flash | $1.00 | $0.30 | $2.50 |
| gemini-3.5-transcribe | $2.00 | $2.00 | $12.00 (~$0.005/min blended) |

At 25 audio tokens/s, one **audio minute costs about $0.0011 of input** on the default model, and
the whole pipeline lands at **$0.003–$0.006 per meeting-minute** once the reference clips, the
prompt and the transcript output are counted. Prices are mirrored in
[`pricing.py`](src/speakerid_gemini/pricing.py); the API exposes no price endpoint, so re-check the
page before quoting a figure.

---

## How it works

```
input (audio or video)
  └─ ffmpeg ──────────── 16 kHz mono mp3 @48k
       └─ Gemini interaction #1 ── reference clips (labelled, ≤10 people × ≤2 samples)
            │                      + the meeting audio
            │                      + a JSON schema: segments[] and speakers[]
            └─ out/
                 transcript.md      real names where known
                 result.json        segments, mapping, confidences, tokens, cost, timings
                 clips/SPEAKER_XX.wav   3–10 s of each unidentified speaker's longest turn
```

With no one enrolled the run is diarization only. With people enrolled the default is **one call**
that does both jobs; `--two-stage` splits it into diarize-then-identify, which bills the meeting
audio twice (+28% measured) but keeps the transcript out of the identification context.

### Reference budget

Capped at **10 people × 2 samples**, documented in `pipeline.py` as `MAX_REFERENCE_PEOPLE` /
`MAX_SAMPLES_PER_PERSON`. At 8 s a sample that is at most 160 s of reference audio = ~4000 tokens
billed on *every* run, which is already more than a 2-minute meeting costs. Beyond that the roster
also starts to dilute the model's attention. People past the cap are skipped and a warning is
printed.

### People database

```
<db>/people.json                  index
<db>/samples/<slug>/001.wav       3–10 s enrollment clips, 16 kHz mono
```

```sh
speakerid-gemini people list   --db <dir>
speakerid-gemini people add    Alice clip.wav --db <dir>
speakerid-gemini people rename Alice "Alice Chen" --db <dir>
speakerid-gemini people merge  Alicia Alice --db <dir>     # source into target
speakerid-gemini people delete Alice --db <dir> --yes
```

`--label SPEAKER_00=Alice` on `process` enrolls that speaker's clip from a previous run
(`--label-from <run dir>`, default the current `--out`), before the new run starts, so the name is
already usable on that same run.

---

## Accuracy — what is actually true

Measured on the synthetic corpus in `samples/` plus one real recording. Read the third row first.

| Test | Result |
| --- | --- |
| **Three real 32-42 min Norwegian meetings** | meeting 1: 1 enrolled person found, **all 3 strangers rejected at 0.05-0.15**; meetings 2 and 3: **3/3 and 3/3 auto-identified** at 0.85-0.95, one 1.5 s interjection correctly left unknown. $0.40 for 110 minutes, 35x realtime, zero `content_blocked` retries. |
| Diarization, 3 English speakers, 7 turns | **7/7 turns**, correct speaker count, correct order |
| Diarization vs ground-truth RTTM (frame-level) | **95.8%** agreement / 4.2% DER-like error — the on-device variant scored 96.1% on the same file |
| Transcript text, English | essentially verbatim; only normalisations ("Eight" → "8", "thirty minute" → "30-minute") |
| Identification, enrolled English speakers, new meeting | **3/3 correct**, confidence 0.95–0.98 |
| Identification, enrolled Norwegian speakers, new meeting | **2/2 correct**, confidence 0.95 |
| Identification, real human enrolled from one half of a pitch video, recognised in the other half against 3 distractors | **correct**, 0.95 |
| **Identification, 2 Norwegian speakers against a roster of 3 enrolled English speakers — nobody in the room was enrolled** | **0/2 rejected.** The model named them `Alice` / `Cara` at 0.85–0.90 confidence and gave fluent reasons ("matches Alice's voice quality, speaking rate and intonation"). Reproducible across `gemini-3.8-flash`, `gemini-3.5-flash` and `gemini-3.1-pro-preview`, in both one-call and two-stage mode, and with a prompt explicitly hardened against it. |

**On real recordings it works. On the synthetic corpus it also names strangers.** Real voices
separated cleanly (strangers rejected at 0.05-0.15 confidence); macOS TTS voices did not
(strangers named at 0.85-0.95). Voices from one TTS engine share a timbre, so the synthetic set is
a harsher test than reality - but the failure below is still what to expect whenever two real
voices are genuinely similar, and nothing measured here covers that case.

Note also that identification is **partly textual**: several decisions cited people addressing each
other by name in the conversation, which a pure embedding cannot do but which means a confident
"voice match" is not always a voice match.

The synthetic failure in detail: the
prompt tells it that "unknown" is the correct answer for a stranger, and it ignores that when the
stranger is the same sex as someone on the roster. Confidence does not separate the two cases
reliably — true matches scored 0.92–0.98, false matches 0.80–0.95 in repeated runs, so
`--min-confidence` (default off) can only trade one error for the other.

A focused pairwise experiment ("are recording A and recording B the same person?") rejected
cross-sex mismatches 4/4 and same-language mismatches 2/2, but same-sex cross-language mismatches
only 2/4. That is why no verification pass is shipped: it would not have fixed the failure.

**Use it accordingly.** Trust a name when you already expect that person in the room; treat the
absence of a name as informative and the presence of one as a suggestion. If you need a real voice
biometric with a measurable decision threshold, the `../local` variant computes actual cosine
similarities (same speaker 0.77–0.91, different speakers ≤0.62) and can be calibrated.

### Timestamps

LLM timestamps are approximate by construction. On a 75 s file they were within a few tenths of a
second of the ground truth, but the model sometimes runs segments past the end of the recording —
those are clamped and a warning is emitted. Do not use them for subtitles. For frame-accurate
timings, send the same audio through `gemini-3.5-transcribe` with `timestamp_granularities:
["word"]` and merge, or use the on-device variant, whose timings come from the diarizer.

### Defect: `content_blocked` on innocuous speech, only on gemini-3.8-flash

Measured 2026-09-18. Ordinary synthetic Norwegian meeting audio (macOS `say`, a scheduling
discussion, nothing remotely sensitive) is rejected by Gemini's *input* filter with
`{'code': 'content_blocked'}`:

| Audio | gemini-3.8-flash | 3.5-flash | 3.5-flash-lite | 3.1-pro-preview | 2.5-flash |
| --- | --- | --- | --- | --- | --- |
| Norwegian clip, 13 s | **0/3 accepted** | 3/3 | 3/3 | 3/3 | 3/3 |
| Norwegian meeting, 49 s | ~50% accepted | — | — | — | — |
| English meeting, 75 s | 4/4 | — | — | — | — |

It is prompt-independent (a bare "Transcribe this." is blocked too), codec-independent (mp3, flac
and wav all block), and non-deterministic on longer files. The tool therefore retries, then
switches to `--fallback-model` (default `gemini-3.5-flash`) and records both in `result.json`
warnings. This is worth knowing before putting Norwegian meetings on the default model.

---

## Test corpus

`samples/` is built by [`scripts/make_samples.sh`](scripts/make_samples.sh) from macOS `say`, so
none of it is confidential and all of it is committed:

| File | Speakers | Length |
| --- | --- | --- |
| `meeting-en-1.mp3` | Samantha / Daniel / Karen | 75 s, 7 turns |
| `meeting-en-2.mp3` | same three, different script | 61 s, 6 turns |
| `meeting-no-1.mp3` | Nora / Sara | 49 s, 5 turns |
| `meeting-no-2.mp3` | same two, different script | 43 s, 5 turns |
| `meeting-*.rttm` | ground truth, exact by construction | |
| `ref/*.mp3` | 8 s single-voice enrollment clips | |

macOS ships exactly **one** Norwegian voice (`Nora`, nb_NO), so the second Norwegian speaker is
`Sara` (da_DK) reading Norwegian bokmål — a genuinely different voice, with Danish pronunciation.

Each meeting is a sequence of non-overlapping utterances with a 0.4 s gap, so the `.rttm` ground
truth is exact rather than hand-annotated. That also means the corpus contains **no overlapping
speech**, which is the single most common failure mode in real meetings and is therefore untested
here.

Real meeting recordings are confidential and are **not** uploaded by any script in this
repository.

---

## Reproducing

```sh
cd gemini
uv python pin 3.12 && uv sync
./scripts/make_samples.sh                      # rebuilds samples/ (needs macOS `say` + ffmpeg)
set -a; . ~/.config/speakerid/gemini.env; set +a

D=./demo/people
uv run speakerid-gemini process samples/meeting-en-1.mp3 --language en --db $D --out demo/en-1
uv run speakerid-gemini process samples/meeting-en-2.mp3 --language en --db $D --out demo/en-2 \
    --label-from demo/en-1 --label SPEAKER_00=Alice --label SPEAKER_01=Ben --label SPEAKER_02=Cara

cd .. && python3 compare/compare.py gemini/samples/meeting-en-1.mp3 --language en \
    --db-gemini gemini/demo/people --db-local ~/.speakerid \
    --truth gemini/samples/meeting-en-1.rttm
```

`demo/` and `out/` are gitignored.

## Credentials

`GEMINI_API_KEY` is read from the environment, else from `--env-file` (default
`~/.config/speakerid/gemini.env`). Source the file in your shell rather than
interpolating it on a command line, so the key never reaches `ps`. `Credentials.__repr__` redacts
the value so it cannot leak through a traceback, and nothing in this package logs or writes it.
