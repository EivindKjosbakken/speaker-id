"""Word-level transcription with mlx-whisper, for languages Parakeet does not cover.

Reads a 16 kHz mono wav and prints {"language": ..., "text": ..., "words": [...]}
as JSON on stdout. Everything else goes to stderr so the Swift CLI can parse stdout.
"""

import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--language", default="no")
    ap.add_argument("--model", default="mlx-community/whisper-large-v3-turbo")
    args = ap.parse_args()

    import mlx_whisper

    result = mlx_whisper.transcribe(
        args.audio,
        path_or_hf_repo=args.model,
        language=args.language,
        word_timestamps=True,
        condition_on_previous_text=False,
        verbose=None,
    )

    words = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []) or []:
            words.append(
                {
                    "word": w["word"].strip(),
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                }
            )
    # Fall back to segment granularity if the model returned no word timings.
    if not words:
        for seg in result.get("segments", []):
            words.append(
                {
                    "word": seg["text"].strip(),
                    "start": float(seg["start"]),
                    "end": float(seg["end"]),
                }
            )

    json.dump(
        {"language": result.get("language", args.language), "text": result.get("text", ""), "words": words},
        sys.stdout,
    )
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
