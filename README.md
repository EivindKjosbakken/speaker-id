# speaker-id

Speaker identification over meeting recordings: work out *who* is talking, not just
*that someone* is, and carry the identity across files so a voice enrolled once is
recognised in every later recording.

Two independent implementations of the same idea live side by side so they can be
compared on the same audio:

| Directory  | Variant | Runs where |
| ---------- | ------- | ---------- |
| `local/`   | Fully on-device: FluidAudio CoreML diarization + WeSpeaker embeddings, Parakeet (en) / mlx-whisper (no) ASR | Apple Silicon, no network after the models are cached |
| `gemini/`  | Cloud variant | Gemini API |
| `soniox/`  | Soniox async ASR + diarization, identification on-device against the same `~/.speakerid` database | Soniox API + Apple Silicon |
| `compare/` | Side-by-side evaluation of the two | — |
| `web/`     | Local browser UI + JSON API over all three variants: upload, watch it run, listen to the voices it could not place, and name them once for every engine | `make -C web run` → <http://127.0.0.1:8008> |

Start with [`local/README.md`](local/README.md) for the on-device CLI; it also documents
the thresholds, the enrolment loop and which model handles which language.
[`web/README.md`](web/README.md) covers the browser app — including the one thing the
CLIs cannot do on their own: naming a voice there enrols it in **both** people
databases, so `local`, `soniox` and `gemini` all recognise that person afterwards.

## Privacy

Recordings processed with this tool are confidential. Nothing under `local/` uploads
audio anywhere: diarization, embeddings and both ASR engines run on the machine. The
cloud variants do send audio — `soniox/` uploads it to Soniox for transcription and
diarization, but still identifies speakers on-device, so no voice embedding ever leaves
the machine. The
enrolled-voice database (`people.json`) holds voice embeddings, which are biometric
data — it is gitignored and should stay outside the repo (default `~/.speakerid`).
