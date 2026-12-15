# soniox — Soniox diarization + speaker identification

A Python CLI (`speakerid-soniox`) that sends a recording to **Soniox** for transcription and
speaker diarization, then answers **who** each Soniox speaker is by matching their voice
against the same `~/.speakerid` database `local/` uses. Names enrolled by either variant are
recognised by the other.

Soniox does the ASR and the "there are N different voices here" part. It cannot do the
"and voice 2 is Alice" part — see [Does Soniox have speaker identification?](#does-soniox-have-speaker-identification)
— so identification runs on-device through `local/`'s embedding model.

```
audio ──ffmpeg──▶ 16 kHz mono wav ──▶ Soniox /v1/files ──▶ /v1/transcriptions
                                          (enable_speaker_diarization: true)
                                                   │
                       speaker-tagged tokens ◀─────┘
                                   │
                          group into turns
                                   │
             per speaker: concat ≤60 s of their own turns ──▶ one wav
                                   │
                       local/ `speakerid match` (WeSpeaker ResNet34, 256-d)
                                   │
                    auto ≥ 0.70 · suggest ≥ 0.65 · else unknown + clip
```

## Setup

```sh
cd soniox
uv python pin 3.12
uv sync

# the identification half needs local/'s Swift binary
cd ../local/SpeakerID && swift build -c release
```

Requirements: Apple Silicon, `ffmpeg` on PATH, `uv`, the FluidAudio CoreML model cache that
`local/` documents, and a Soniox API key in `~/.config/soniox/credentials` (or
`$SONIOX_API_KEY`). The key is only ever sent in an `Authorization` header — never in argv,
never printed, never written into any output file.

## Usage

```sh
# from the repo root
S="uv run --project soniox speakerid-soniox"

# 1. transcribe + diarize with Soniox, then identify against ~/.speakerid
$S process meeting.m4a --language no --db ~/.speakerid

# 2. name whoever came back unknown (this enrols them into the shared DB)
$S process meeting.m4a --language no --db ~/.speakerid --label SPEAKER_01=Person-C

# 3. reuse a Soniox response you already paid for
$S process meeting.m4a --language no --db ~/.speakerid \
    --soniox-json .../soniox.json

# database — delegated to local/, which owns it
$S people --db ~/.speakerid list
$S people --db ~/.speakerid rename Person-C Lars

# what Soniox actually billed
$S usage --since 2026-09-18
```

### `process` options

| Flag | Meaning |
| ---- | ------- |
| `--language en\|no\|…` | Soniox `language_hints` value; omitting the hint lets Soniox auto-detect |
| `--db <dir>` | people database directory, shared with `local/` (default `~/.speakerid`) |
| `--out <dir>` | output directory (default `<input>.soniox-speakerid`) |
| `--label SPEAKER_XX=Name` | enrol that speaker under `Name`; repeatable |
| `--soniox-json <file>` | reuse a saved `{upload, transcription, transcript}` response — no API call, no cost |
| `--id-engine local\|soniox` | identification engine; `soniox` does not exist (see below) |
| `--model <id>` | Soniox model (default `stt-async-v5`) |
| `--voice-seconds N` | speech per speaker used to build the voice sample (default 60) |
| `--min-turn-seconds N` | shortest turn allowed into the voice sample (default 2) |
| `--speakerid-bin <path>` | path to `local/`'s `speakerid` binary |

### Outputs

```
<out>/transcript.md          turns with real names where known
<out>/result.json            turns, speakers, every per-person score, mapping,
                             cost estimate, per-stage timings
<out>/voice/SPEAKER_XX.wav   the ≤60 s voice sample each identification was made from
<out>/clips/SPEAKER_XX.wav   3–10 s to listen to, for speakers we could not place
<out>/audio-16k.wav          the decoded working audio
```

An unidentified speaker prints the same hint `local/` prints:

```
UNKNOWN SPEAKER_01 — listen: <path> — label with --label SPEAKER_01=Name
```

`result.json` is deliberately shaped so `compare/compare.py` can read it unmodified:

```sh
python3 compare/compare.py \
    --gemini-result recordings/<meeting>/soniox.out/result.json \
    --local-result  recordings/<meeting>/local.out/result.json
```

(that script has two slots, `--gemini-result` and `--local-result`; a Soniox run passed into
the first slot is labelled `gemini` in its table — the numbers are ours, the header is not.)

## Soniox API research (verified 2026-09-18)

### The current async API

`https://api.soniox.com/v1`, three calls, the standard pattern:

1. `POST /v1/files` — multipart upload, returns `{id, filename, size, …}`.
2. `POST /v1/transcriptions` — `{model, file_id, enable_speaker_diarization,
   enable_language_identification, language_hints, context, …}`, returns `{id, status}`.
3. `GET /v1/transcriptions/{id}` until `status == "completed"`, then
   `GET /v1/transcriptions/{id}/transcript`.

Model in use: `stt-async-v5`. The full REST surface is Files, Transcriptions, STT models, TTS
generate/models/voices, auth, usage and concurrency — the machine-readable schema at
<https://soniox.com/docs/openapi.yaml> lists exactly 20 paths and no speaker-management
endpoint. Endpoint list: <https://soniox.com/docs/api-reference>.

### Diarization and the speaker token format

`enable_speaker_diarization: true`. Every token then carries a `speaker` field, a string
number: `{"text": "Eh", "start_ms": 67830, "end_ms": 67890, "confidence": 0.95,
"speaker": "1", "language": "no"}`. Labels are per transcription and anonymous —
"Speaker 1", "Speaker 2" — and are **not** stable across files. Up to 15 speakers per
transcription; async is documented as materially more accurate than real-time because the
model sees the whole file. <https://soniox.com/docs/stt/concepts/speaker-diarization>

We group tokens into turns on a speaker change or a silence longer than 2 s, the same rule
a production script uses.

### Language hints

`language_hints: ["no"]` (array of BCP-47-ish codes; `en`, `no`, …), with
`language_hints_strict: true` to force the model to stay inside them. Omitted → auto-detect.
`enable_language_identification: true` puts a `language` field on every token, which is how
we can see Norwegian meetings drifting into `en`, `da` or `nl` on short or noisy tokens.
The three archived responses were made **without** hints
(`"language_hints": null`); this CLI always sends one when `--language` is given.

### Does Soniox have speaker identification?

**No — not in the current API.** Confirmed three ways on 2026-09-18:

1. The OpenAPI schema <https://soniox.com/docs/openapi.yaml> contains exactly one
   speaker-related request field in the entire API, `enable_speaker_diarization`
   ("When `true`, speakers are identified and separated in the transcription output"), and
   exactly one response field, `speaker` ("Speaker identifier. Only present when speaker
   diarization is enabled"). There is no enrolment, profile, candidate-speaker or
   speaker-management path.
2. The API reference index <https://soniox.com/docs/api-reference> lists the whole v1
   surface: Files, Transcriptions, STT models, TTS, Voices, auth, usage, concurrency. The
   `/v1/voices` endpoints are **TTS voice cloning**, not speaker recognition.
3. The diarization concept page <https://soniox.com/docs/stt/concepts/speaker-diarization>
   describes anonymous labels only, "without any manual labeling or extra metadata", and
   never mentions enrolling or naming a voice.

Enrolment-based identification did exist in the **deprecated legacy gRPC API**
(`enable_speaker_identification`, `cand_speaker_names`, and `AddSpeaker` /
`AddSpeakerAudio` speaker-management RPCs, driven by the `manage_speakers` sample in the old
Python library). Those pages are indexed under
`soniox.com/docs/speech-to-text-legacy/api-frameworks/grpc-api-reference` but **now return
HTTP 404** — verified with a direct request on 2026-09-18 — so the legacy documentation has
been withdrawn along with the feature. Treat legacy speaker identification as gone.

Consequence for this repo: `--id-engine soniox` exists as a flag and fails loudly with that
citation. `--id-engine local` is the default and the only working engine. This is not a
workaround we prefer — it is the only option Soniox leaves.

### Pricing

<https://soniox.com/pricing> (read 2026-09-18), async (file) tier:

| | async | real-time |
| --- | --- | --- |
| input audio tokens | $1.50 / 1M | $2.00 / 1M |
| input text tokens | $3.50 / 1M | $4.00 / 1M |
| output text tokens | $3.50 / 1M | $4.00 / 1M |
| **≈ per hour of audio** | **$0.10** | $0.12 |

~30,000 input audio tokens per hour of audio, ~15,000 output text tokens per hour of speech.
Diarization, language identification, smart formatting and translation are included in that
rate — diarization is **not** an extra charge.

Measured against the real bill rather than the price list: `GET /v1/usage/summary` for
2026-09-18 returned 7 requests, 1.969 h of audio, **$0.2110 total — $0.1072 per hour**, split
$0.0934 input / $0.1176 output. `speakerid-soniox usage --since <day>` prints exactly that.

## Design notes

- **One voice sample per Soniox speaker.** Up to 60 s is taken from that speaker's own
  longest turns (≥ 2 s each, longest first, then replayed in chronological order) and
  concatenated by exact sample slicing — no re-encode, no resample. A long turn is the least
  likely to contain a second voice.
- **Identification is delegated, not reimplemented.** `local/`'s Swift binary gained three
  subcommands — `embed` (256-d L2-normalised embedding as JSON), `match` (per-person scores
  and the decision) and `enroll` (add a sample under a name). Each runs the diarizer with
  `numSpeakers: 1` over the sample, so the embedding comes out of exactly the code path that
  produces `local/`'s per-cluster embeddings. Scoring is therefore identical by construction:
  `0.5·cos(centroid) + 0.5·max over samples`, auto at 0.70, suggest at 0.65, all read from
  the shared `<db>/config.json`.
- **Enrolment happens before matching**, as in `local/`, so `--label` on one speaker
  immediately affects the others' scores in the same run.
- **Speakers with under 1.5 s of speech are reported, not embedded.** Soniox emits phantom
  speakers of a few hundred milliseconds; the embedding model errors out on them, so they are
  listed as `unknown — too little speech to embed` instead of failing the run.

## Known limits

- **Soniox diarization decides who the candidates are, and it is the weakest link.** On the
  three test meetings it merged two distinct voices into one label once, and invented a
  0.4–0.6 s phantom speaker twice. A merged label produces a mixed voice sample whose
  embedding sits between the two people and matches neither.
- No overlap handling: Soniox assigns every token to exactly one speaker, so crosstalk lands
  wherever Soniox put it.
- Identification costs one `speakerid match` subprocess per speaker (≈ 0.3 s each, CoreML
  model load included).
- Voice embeddings are biometric data. `people.json` lives outside the repo and is
  gitignored, and so is `samples-private/`.
