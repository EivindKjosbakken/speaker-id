#!/usr/bin/env bash
# Build the synthetic, non-confidential test corpus with macOS `say` + ffmpeg.
#
# Why synthetic: Real meeting recordings must not be uploaded to Gemini
# until he approves, so every test asset here is machine-generated speech.
#
# Output (all 16 kHz mono mp3, ~32 kbit/s so they are small enough to commit):
#   samples/meeting-en-1.mp3   3 speakers, ~90 s  (Samantha / Daniel / Karen)
#   samples/meeting-en-2.mp3   same 3 voices, different script
#   samples/meeting-no-1.mp3   2 speakers, ~60 s  (Nora / Sara)
#   samples/meeting-no-2.mp3   same 2 voices, different script
#   samples/ref/<voice>.mp3    ~8 s single-voice enrollment clip
#
# Voice caveat: macOS ships exactly ONE Norwegian voice (Nora, nb_NO). The second
# Norwegian speaker is Sara (da_DK) reading Norwegian bokmal text - a genuinely
# distinct voice, but with Danish pronunciation. Noted in README.md.
set -euo pipefail

cd "$(dirname "$0")/.."
OUT=samples
REF=$OUT/ref
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT" "$REF"

# say -> 16 kHz mono mp3
utter() { # utter <voice> <rate> <outfile> <text>
  local voice=$1 rate=$2 out=$3 text=$4
  say -v "$voice" -r "$rate" -o "$TMP/u.aiff" "$text"
  ffmpeg -loglevel error -y -i "$TMP/u.aiff" -ar 16000 -ac 1 -b:a 32k "$out"
}

join_mp3() { # join_mp3 <out> <parts...>
  local out=$1; shift
  : >"$TMP/list.txt"
  for p in "$@"; do printf "file '%s'\n" "$(cd "$(dirname "$p")" && pwd)/$(basename "$p")" >>"$TMP/list.txt"; done
  ffmpeg -loglevel error -y -f concat -safe 0 -i "$TMP/list.txt" -ar 16000 -ac 1 -b:a 32k "$out"
}

silence() { ffmpeg -loglevel error -y -f lavfi -i anullsrc=r=16000:cl=mono -t "$1" -b:a 32k "$2"; }

dur() { # seconds of an audio file (no ffprobe on this machine)
  { ffmpeg -i "$1" 2>&1 || true; } | sed -n 's/.*Duration: \([0-9]*\):\([0-9]*\):\([0-9.]*\).*/\1 \2 \3/p' |
    awk '{printf "%.3f", $1*3600 + $2*60 + $3}'
}

# Ground truth. Each utterance is one speaker with no overlap, so the RTTM is
# exact by construction - that is the point of building the corpus this way.
GAP=0.4
rttm_reset() { RT_T=0; RT_FILE=$1; : >"$RT_FILE"; }
rttm_add() { # rttm_add <speaker> <utterance file>
  local d; d=$(dur "$2")
  awk -v f="$(basename "${RT_FILE%.rttm}")" -v s="$1" -v st="$RT_T" -v d="$d" \
    'BEGIN{printf "SPEAKER %s 1 %.3f %.3f <NA> <NA> %s <NA> <NA>\n", f, st, d, s}' >>"$RT_FILE"
  RT_T=$(awk -v a="$RT_T" -v b="$d" -v g="$GAP" 'BEGIN{printf "%.3f", a+b+g}')
}

# reference clips are hard-trimmed to 8 s (the people-DB sample cap is 3-10 s)
ref_utter() { utter "$1" "$2" "$TMP/ref.mp3" "$4"; ffmpeg -loglevel error -y -i "$TMP/ref.mp3" -t 8 -ar 16000 -ac 1 -b:a 32k "$3"; }

echo "==> reference clips (8 s each)"
ref_utter Samantha 175 "$REF/samantha.mp3" "This is a short enrollment recording. I am reading a few neutral sentences so that the system can learn the sound of my voice. Nothing here is confidential, it is only a microphone check."
ref_utter Daniel   170 "$REF/daniel.mp3"   "This is a short enrollment recording. I am reading a few neutral sentences so that the system can learn the sound of my voice. Nothing here is confidential, it is only a microphone check."
ref_utter Karen    175 "$REF/karen.mp3"    "This is a short enrollment recording. I am reading a few neutral sentences so that the system can learn the sound of my voice. Nothing here is confidential, it is only a microphone check."
ref_utter Nora     170 "$REF/nora.mp3"     "Dette er et kort opptak for registrering. Jeg leser noen nøytrale setninger slik at systemet kan lære hvordan stemmen min høres ut. Ingenting her er konfidensielt."
ref_utter Sara     170 "$REF/sara.mp3"     "Dette er et kort opptak for registrering. Jeg leser noen nøytrale setninger slik at systemet kan lære hvordan stemmen min høres ut. Ingenting her er konfidensielt."

echo "==> english meeting 1 (Samantha=Alice, Daniel=Ben, Karen=Cara)"
rttm_reset "$OUT/meeting-en-1.rttm"
silence 0.4 "$TMP/gap.mp3"
i=0; parts=()
add() { i=$((i+1)); local f; f=$(printf "$TMP/en1-%02d.mp3" "$i"); utter "$1" "$2" "$f" "$3"; rttm_add "$1" "$f"; parts+=("$f" "$TMP/gap.mp3"); }
add Samantha 175 "Good morning everyone, thanks for joining the weekly product sync. I want to spend most of today on the speaker identification work and then look at the rollout plan for next week."
add Daniel   170 "Morning. On my side the diarization pipeline is basically finished. It splits the recording into turns and labels each one, but it still has no idea who any of those people actually are."
add Karen    175 "That matches what I saw in the last test run. We had four distinct voices in a thirty minute recording and the labels were stable, they were just called speaker zero through speaker three."
add Samantha 175 "Right, and that is the gap. If we can enrol a short voice sample for each person once, then every later meeting should resolve those anonymous labels into real names automatically."
add Daniel   170 "Eight seconds of clean speech per person seems to be enough. The tricky part is people who talk over each other, because then the reference match gets a mixture of two voices and confidence drops."
add Karen    175 "We should also decide what happens when the system is not sure. My preference is that it says unknown and hands you a clip to listen to, rather than guessing a name and being confidently wrong."
add Samantha 175 "Agreed, a wrong name in a meeting transcript is much worse than a blank. Let us keep the confidence threshold conservative for the first version and review it after a couple of weeks of real usage."
join_mp3 "$OUT/meeting-en-1.mp3" "${parts[@]}"

echo "==> english meeting 2 (same three voices, new script)"
rttm_reset "$OUT/meeting-en-2.rttm"
i=0; parts=()
add2() { i=$((i+1)); local f; f=$(printf "$TMP/en2-%02d.mp3" "$i"); utter "$1" "$2" "$f" "$3"; rttm_add "$1" "$f"; parts+=("$f" "$TMP/gap.mp3"); }
add2 Karen    175 "Let us start with the numbers from last week. We processed about forty hours of audio and the cost came out well under what we had budgeted, which was a pleasant surprise."
add2 Daniel   170 "The cost is dominated by the audio tokens rather than the text we get back, so longer meetings scale almost linearly. A one hour recording is still cheap compared with a human taking notes."
add2 Samantha 175 "What about accuracy on the identification step, did the enrolment samples from the first round actually hold up when we ran them against completely new recordings?"
add2 Karen    175 "They did. Every person we had enrolled was matched correctly, and the two guests we had never heard before were reported as unknown, which is exactly the behaviour we asked for."
add2 Daniel   170 "One thing to flag is that the timestamps are approximate. The speaker order and the words are reliable, but the start and end times drift by a second or two in longer recordings."
add2 Samantha 175 "That is acceptable for meeting notes. If someone needs frame accurate subtitles we can send the same file through a dedicated transcription model afterwards and merge the results."
join_mp3 "$OUT/meeting-en-2.mp3" "${parts[@]}"

echo "==> norwegian meeting 1 (Nora=Ingrid, Sara=Mette)"
rttm_reset "$OUT/meeting-no-1.rttm"
i=0; parts=()
addn() { i=$((i+1)); local f; f=$(printf "$TMP/no1-%02d.mp3" "$i"); utter "$1" "$2" "$f" "$3"; rttm_add "$1" "$f"; parts+=("$f" "$TMP/gap.mp3"); }
addn Nora 170 "God morgen, da tar vi det ukentlige møtet om talegjenkjenning. Jeg vil bruke mesteparten av tiden på hvordan vi kjenner igjen hvem som snakker."
addn Sara 170 "Ja, hos meg er selve oppdelingen av lyden ferdig. Systemet finner ut når en ny person begynner å snakke, men det vet fortsatt ikke hva personen heter."
addn Nora 170 "Det er akkurat det vi må løse. Hvis vi tar opp åtte sekunder med tale fra hver person én gang, så burde systemet kunne finne navnet automatisk i alle senere møter."
addn Sara 170 "Jeg er enig. Og når systemet er usikkert, så bør det si ukjent og gi oss et lydklipp vi kan lytte til, i stedet for å gjette på feil navn."
addn Nora 170 "Bra. Da holder vi terskelen forsiktig i første versjon, og så ser vi på tallene igjen om et par uker når vi har kjørt ekte møter gjennom systemet."
join_mp3 "$OUT/meeting-no-1.mp3" "${parts[@]}"

echo "==> norwegian meeting 2 (same two voices, new script)"
rttm_reset "$OUT/meeting-no-2.rttm"
i=0; parts=()
addn2() { i=$((i+1)); local f; f=$(printf "$TMP/no2-%02d.mp3" "$i"); utter "$1" "$2" "$f" "$3"; rttm_add "$1" "$f"; parts+=("$f" "$TMP/gap.mp3"); }
addn2 Sara 170 "La oss begynne med tallene fra forrige uke. Vi kjørte omtrent førti timer med lyd, og kostnaden ble lavere enn vi hadde regnet med."
addn2 Nora 170 "Kostnaden styres av lengden på lydfilen, ikke av teksten vi får tilbake. Et møte på en time er fortsatt billig sammenlignet med at noen sitter og skriver referat."
addn2 Sara 170 "Hva med selve gjenkjenningen, holdt opptakene fra første runde da vi testet dem mot helt nye møter?"
addn2 Nora 170 "Ja, alle som var registrert ble gjenkjent riktig, og gjesten vi aldri hadde hørt før ble meldt som ukjent. Det er akkurat slik vi ville ha det."
addn2 Sara 170 "En ting jeg vil nevne er at tidspunktene er omtrentlige. Rekkefølgen og ordene stemmer, men start og slutt kan bomme med et sekund eller to."
join_mp3 "$OUT/meeting-no-2.mp3" "${parts[@]}"

echo
for f in "$OUT"/*.mp3 "$REF"/*.mp3; do
  printf "%-34s %6s KB  %ss\n" "$f" "$(( $(stat -f%z "$f") / 1024 ))" \
    "$(dur "$f")"
done
