# local — fully on-device speaker identification

A Swift CLI (`speakerid`) that takes any audio or video file and answers **who said what**,
entirely on the machine. Voices are enrolled once into a small database and recognised
automatically in every later recording.

Nothing leaves the Mac. The CoreML models come from the
[FluidAudio](https://github.com/FluidInference/FluidAudio) Swift package and are read from
the cache FluidVoice already populated; `ModelHub.offlineMode` is switched on so the CLI
never downloads into, or purges, that cache.

## What does what

| Stage | Model | Notes |
| ----- | ----- | ----- |
| Decode / resample | `ffmpeg` | anything ffmpeg reads → 16 kHz mono PCM |
| Diarization | pyannote **community-1** segmentation + VBx/AHC clustering (`FluidAudio.OfflineDiarizerManager`) | `Segmentation.mlmodelc`, `FBank.mlmodelc`, `PldaRho.mlmodelc` |
| Speaker embedding | **WeSpeaker ResNet34**, 256-d, L2-normalised (`Embedding.mlmodelc`) | the same embedding the diarizer clusters with, so enrolment and clustering agree |
| ASR — `--language en` | **Parakeet TDT 0.6B v2** (English-only CoreML) | fast, word-level timings |
| ASR — `--language no` | **mlx-whisper `mlx-community/whisper-large-v3-turbo`** | subprocess into `local/asr-whisper` |

### Language coverage — why Norwegian is not Parakeet

Parakeet TDT 0.6B **v3** is multilingual but its 25 languages are
bg, hr, cs, da, nl, en, et, fi, fr, de, el, hu, it, lv, lt, mt, pl, pt, ro, sk, sl, es, sv,
ru, uk — **Norwegian is not among them** (verified against the NVIDIA model card). Danish
and Swedish are, Norwegian is not. So:

- `--language en` → Parakeet **v2** (English-only, the highest-recall English model, and the
  only Parakeet whose files are complete in the local cache — see *Known limits*).
- `--language no` → mlx-whisper large-v3-turbo, which does cover Norwegian.

Diarization and speaker recognition are **language-independent**: the same community-1 +
WeSpeaker stack runs for both, so cross-language recognition works — a voice enrolled from a
57-second English clip was auto-recognised in a Norwegian-context meeting at 0.81.

`--language` is a user-set flag with no detection. Setting it wrong still produces mostly
correct text (Whisper largely follows the audio) but invites hallucinated filler in silence,
so set it to the language actually spoken.

## Setup

```sh
# 1. build the CLI
cd local/SpeakerID
swift build -c release            # binary at .build/release/speakerid

# 2. Norwegian ASR deps (first run also downloads the whisper weights, ~1.6 GB)
cd ../asr-whisper
uv python pin 3.12
uv sync
```

Requirements: Apple Silicon, macOS 14+, Swift 6, `ffmpeg` on PATH, `uv`, and the FluidAudio
model cache at `~/Library/Application Support/FluidAudio/Models/` (installed by FluidVoice;
override with `FLUIDAUDIO_MODELS_DIR`).

## Usage

```sh
S=local/SpeakerID/.build/release/speakerid

# 1. enrol a known voice from a solo recording
$S process pitch.mov --language en --db ~/.speakerid --label SPEAKER_00=Alice

# 2. process a meeting — known voices are named, unknown ones get a clip to listen to
$S process meeting.wav --language no --db ~/.speakerid

# 3. label the ones you recognised; matching re-runs for the rest
$S process meeting.wav --language no --db ~/.speakerid \
    --label SPEAKER_01=Person-A --label SPEAKER_02=Person-B

# single-voice helpers — one clip in, one voice out (used by soniox/)
$S embed  voice.wav --db ~/.speakerid              # 256-d L2-normalised embedding, JSON
$S match  voice.wav --db ~/.speakerid              # per-person scores + decision, JSON
$S enroll voice.wav --db ~/.speakerid --name Lars  # add the clip as a sample

# database management
$S people list   --db ~/.speakerid
$S people rename --db ~/.speakerid Person-A Lars
$S people merge  --db ~/.speakerid Person-A Lars      # source into target
$S people delete --db ~/.speakerid Person-A --yes
```

### `process` options

| Flag | Meaning |
| ---- | ------- |
| `--language en\|no` | ASR engine selection (user-set; no auto-detection) |
| `--db <dir>` | people database directory (default `~/.speakerid`) |
| `--out <dir>` | output directory (default `<input>.speakerid`) |
| `--label SPEAKER_XX=Name` | enrol that cluster under `Name`; repeatable |
| `--speakers N` | force the speaker count instead of auto-detecting |
| `--clustering-threshold D` | diarizer AHC cut distance (default 0.70; **larger merges more**) |
| `--auto-threshold` / `--suggest-threshold` | override the recognition thresholds for one run |
| `--no-transcribe` | diarize + match only (fast; good for calibration) |
| `--max-seconds N`, `--start-seconds N` | process only a window of the file |
| `--dump-embeddings <file>` | write the raw per-cluster embeddings to JSON, for calibration |
| `--whisper-project`, `--whisper-model` | point at a different uv project / whisper model |

### `embed` / `match` / `enroll`

These take a file that holds **one** voice — a solo clip, or another tool's concatenation of
one speaker's turns — and run the diarizer over it with `numSpeakers: 1`, so the embedding
comes out of exactly the code path `process` uses per cluster. `match` applies the same
`0.5·centroid + 0.5·max-sample` score and the same thresholds from `<db>/config.json`. They
exist so a different front end (`soniox/`) can share this database without reimplementing any
of it; `process` does not need them.

### Outputs

```
<out>/transcript.md     turns with real names where known
<out>/result.json       turns, speakers, every per-person score, clip paths, per-stage timings
<out>/clips/SPEAKER_XX.wav   3–10 s of the cleanest single-speaker audio, for unknown clusters
<out>/audio-16k.wav     the decoded working audio
```

For an unrecognised cluster the CLI prints

```
UNKNOWN SPEAKER_01 — listen: <path> — label with --label SPEAKER_01=Name
```

## Recognition thresholds

For each cluster the CLI computes a 256-d embedding (duration-weighted mean of the
diarizer's per-chunk embeddings, L2-normalised) and scores it against every enrolled person:

```
score = 0.5 · cos(person centroid, cluster) + 0.5 · max over enrolled samples cos(sample, cluster)
```

| Threshold | Default | Meaning |
| --------- | ------- | ------- |
| `autoThreshold` | **0.70** | at or above: named automatically |
| `suggestThreshold` | **0.65** | between the two: reported as `MAYBE`, clip still written |
| below | | `unknown`, clip written |

Both live in `<db>/config.json` (written with defaults on first run) together with
`centroidWeight`. They are **measured, not guessed**. On three real recordings:

| | cosine |
| --- | --- |
| same speaker, same recording (two halves of one clip) | 0.91 |
| same speaker, different recordings, different language | **0.768 – 0.812** |
| different speakers | **≤ 0.616** |

The gap 0.616 → 0.768 is wide and clean, so 0.70 sits in the middle of it, and 0.65 is the
lowest suggest floor that does not start flagging speakers already known to be different.
The CLI prints the full cluster×cluster and cluster×person cosine matrices on every run, so
the separation is always visible rather than assumed.

Note the diarizer's own `--clustering-threshold` is a *Euclidean distance on unit-normalised
embeddings* (0…2, larger merges more) and is a different quantity from these cosine
thresholds; it only decides how many clusters come out.

## Known limits

- **Parakeet v3 is not used.** The cached `parakeet-tdt-0.6b-v3-coreml` predates FluidAudio
  0.15, which now requires `JointDecisionv3.mlmodelc` and an int8/int4 encoder that the
  cache does not have. Fetching those would write into `~/Library`, so the English path uses
  v2 instead — which is English-only but stronger on English anyway. v3 would not have
  helped for Norwegian regardless.
- Enrolment stores one embedding per labelled cluster. More samples per person (different
  rooms, microphones, moods) raise the `max-sample` term and make recognition sturdier; two
  or three recordings per person is a realistic target.
- Voice embeddings are biometric data. `people.json` is gitignored and belongs outside the
  repo.
