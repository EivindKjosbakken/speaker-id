# web — a local UI over all three engines

A small FastAPI + htmx app that drives the three command lines in this repo from a
browser: upload a recording, watch it process, listen to the voices it could not
place, name them, and get a transcript with real names in it.

It adds no speech processing of its own. Every engine is invoked exactly as its own
README documents, and the result is read back from that engine's `result.json`.

```sh
cd web
uv sync
make run          # http://127.0.0.1:8008
```

![the upload screen](docs/screenshots/upload.png)

## What it does that the CLIs do not

**Naming a voice once teaches all three engines.** `local/` and `soniox/` share
`~/.speakerid/people.json` (256-d WeSpeaker embeddings); `gemini/` needs actual
reference clips in `~/.speakerid/people/`. When you name a speaker in the UI, the
app enrols into **both**:

| database | what goes in | how |
| --- | --- | --- |
| `~/.speakerid/people.json` | the embedding of up to 60 s of that speaker's own turns | `speakerid enroll <voice.wav> --name X` |
| `~/.speakerid/people/` | one 3–10 s clip of the same speaker | `speakerid-gemini people add X <clip.wav>` |

so the next recording is recognised whichever engine you choose. This was measured, not assumed: a voice named from a `local` run came back as
`auto 0.899` on `local`, `auto 0.851` on `soniox` and was named by `gemini` from
the clip alone.

**Naming costs nothing.** The audio, the turn boundaries and the engine's response
are already on disk, so labelling never re-runs transcription — no second Soniox or
Gemini bill. After an enrolment the app re-scores the remaining unplaced speakers
with `speakerid match`, the same subprocess `soniox/` uses.

## UX rules

The standing rule for this app:

> "I should always get the option: the drop-down with the people — it doesn't work,
> it doesn't come underneath the voice. It should always say: choose from the
> drop-down, or add a new speaker."

So, everywhere the app asks *who is this?* — the review cards, the "wrong person?"
box on a transcript turn, the ✗ Wrong panel on `/audit` — it renders the same
control, `templates/_macros.html :: people_picker`, directly under the audio player:

* a real `<select>` of everyone either database knows, with their sample count,
* `— choose a known person —` first and `+ Add new speaker…` last,
* choosing `+ Add new speaker…` reveals the text box; choosing a person hides it,
* nothing is `required` in HTML: a hidden required field cannot be focused, so the
  browser would silently refuse to submit. An empty pick is answered by the server
  with its own message inside the swapped-in fragment.

There is no `<datalist>` anywhere. A datalist *looks* like a drop-down and is not
one: it only filters as you type, offers nothing on click in some browsers, and
accepts anything typed — which is how the same person ends up in the database twice.

`static/app.js` is the whole behaviour, and both its listeners are delegated from
`document`, because htmx replaces these fragments wholesale and a listener bound to
the element would go with the old copy.

## Screens

| Route | What |
| --- | --- |
| `/` | upload (file, optional title, language `en`/`no`, engine `local`/`soniox`/`gemini`) + recent recordings with live status |
| `/r/{id}` | processing status, polled every 2 s; then the transcript, coloured per speaker, with per-turn "wrong person?" reassign and `.md` / `.json` / `.srt` downloads |
| `/label` | **the complete labelling queue**: every voice awaiting a human decision in every recording on one page, grouped by meeting, oldest first — unknowns get picker / Save / Skip / Noise; proposed names get ✓ Correct / ✗ Wrong. The header splits the open total into names needed and proposals to confirm. |
| `/r/{id}/review` | every speaker, in sections — **Needs a name** (picker + Save / Skip / Noise), **Predicted — please confirm** (✓ Correct / ✗ Wrong), then collapsed **Resolved** and **Skipped / noise**. The header counts them: "3 to name · 2 to confirm · 1 resolved" |
| `/audit` | every unconfirmed prediction across every recording, least certain first: meeting, speaker, predicted name, score, player, ✓ Correct / ✗ Wrong |
| `/people` | everyone enrolled, with sample counts, per-sample playback, rename, merge and delete across both databases |

### Naming one voice re-scores all the others

`/label` is one queue, not a tour of the recordings or the separate audit screen: it
includes unknown voices and every unconfirmed automatic prediction. The same person
can turn up as an unknown in five meetings, and naming them should update all five. So a save there
enrols the voice and then re-runs `speakerid match` for **every** other unnamed
voice in the database, not only the ones in that recording. A match costs about half
a second, so they run four at a time and the writes are applied together; "Recheck
all" does the same sweep on demand.

### The re-score never reloads the page

The sweep finishes while you are in the middle of typing a name, and the first
version answered it by re-rendering the whole list — which threw away open pickers,
half-typed names and playing audio at random moments. It does not any more:

- every speaker row carries `updated_at`, stamped only when its decision, name or
  score actually *changed*, so an unchanged re-score moves nothing;
- the status strip polls `/partials/work?since=…` every 2 s and the answer is the
  strip's own text plus an `hx-swap-oob` copy of **only** the cards that moved. No
  fragment on any screen targets the list any more;
- the poll runs only while there is background work outstanding and stops itself
  when the queue drains — an idle page makes no requests at all;
- a card you are *working in* — focus inside it, a person picked, a name half-typed,
  audio playing — is never replaced. `app.js` cancels the out-of-band swap for it
  (`htmx:oobBeforeSwap` is cancelable) and appends a "score updated — refresh this
  card" badge instead, which fetches `/partials/card/{rid}/{sid}` when clicked.
  Saving the card redraws it anyway. "Something is selected" is not the test for
  this — a suggested card ships with a name pre-selected — "selected something other
  than what the server rendered" is (`option.defaultSelected`);
- a card the sweep has now placed is not yanked out of the list under the cursor: it
  is replaced by a one-line "✓ Name — recognised while you were working" note that
  fades out on its own.

### The page never slides under the cursor

A card that settles *above* what you are reading is still a height change, and the
list below it moves down — "it's slowly skipping downwards". Chrome absorbs that
with `overflow-anchor`; Safari has no such thing, so the page compensates itself:

- before any swap, `app.js` notes where the first card at or below the top of the
  viewport is, *by id* (the swap may replace the node, but the replacement carries
  the same id), and afterwards scrolls by exactly how far that card moved;
- the settled-card note is held at the height of the card it replaces while it
  fades, so a four-second height animation never drags the list down over four
  seconds — only the opacity is animated, and the height is dropped in one step at
  the end, inside the same compensation;
- measured: five rounds of cards settling above the viewport move the card under a
  fixed point on screen by **1 px in total**, and never change which card that is.

### Calendar attendee chips

If `web/data/attendees.json` exists — keyed by recording id, with `event_title`,
`start` and `attendees[{name, email, role}]` — each meeting on `/label` shows who
the calendar says was there, and each card gets a chip per attendee. Clicking one
selects that person in the picker when they are already enrolled, and otherwise
switches to "Add new speaker…" with the name filled in, so a name the calendar
already spells correctly is not retyped. A chip for someone already given to
another speaker *in the same recording* is greyed out: one person cannot be two of
the voices in one meeting. Nothing in this app fetches the file, it is only ever a
suggestion, and without it the page simply has no chips.

### Confirming a prediction is what teaches the database

A prediction costs the databases nothing: the engine only matched the voice against
what was already enrolled. **✓ Correct** is the moment that voice becomes worth
keeping, so it enrols this recording's sample under that person — the same enrolment
naming an unknown speaker does. **✗ Wrong** opens the picker, enrols under whoever
you choose instead, and *removes* the sample the wrong name was holding, so a
mistake never leaves the wrong person learning the wrong voice.

Every enrolment is keyed by the recording and the speaker it came from, so clicking
✓ Correct twice adds one sample, not two.

![the transcript player](docs/screenshots/transcript.png)

An engine whose credentials are missing is shown disabled on the upload form rather
than failing at run time; `GET /api/engines` says why.

## JSON API

| Method | Path | Notes |
| --- | --- | --- |
| `POST` | `/api/recordings` | multipart `file`, `language`, `engine`, optional `title`; returns `202` with the id |
| `GET` | `/api/recordings` · `/api/recordings/{id}` | status, stage, speakers, log tail |
| `GET` | `/api/recordings/{id}/speakers` | decision, person, score, every per-person score |
| `GET` | `/api/recordings/{id}/clip/{speaker}.wav` | the 3–10 s review clip |
| `GET` | `/api/recordings/{id}/voice/{speaker}.wav` | the ≤60 s enrolment sample |
| `POST` | `/api/recordings/{id}/speakers/{speaker}/label` | `{"name": "..."}`, `{"person_id": "..."}` or `{"action": "confirm"\|"skip"\|"noise"}` — `confirm` keeps the predicted name and enrols this recording's sample under it |
| `GET` | `/api/recordings/{id}/transcript?format=md\|json\|srt` | rendered from the current names |
| `GET` `POST` | `/api/people` | list; `POST` enrols a new person from an uploaded clip (multipart `file`, `name`) |
| `GET` `PATCH` `DELETE` | `/api/people/{id}` | read, rename, delete (both databases) |
| `POST` | `/api/people/{id}/merge` | `{"target": "<person id>"}` |
| `GET` | `/api/people/{id}/samples/{local\|gemini}/{n}.wav` | sample playback |
| `GET` | `/healthz` · `/api/engines` | readiness and which engines are configured |

A recording is shown by its `title` when the uploader passed one, and by its
filename when it did not; both are always in the JSON.

```sh
curl -F file=@meeting.m4a -F language=no -F engine=local \
     -F "title=Weekly sync" \
     http://127.0.0.1:8008/api/recordings
curl "http://127.0.0.1:8008/api/recordings/<id>/transcript?format=srt"
```

## How the engines are invoked

```sh
# local
local/SpeakerID/.build/release/speakerid process <file> \
    --language <en|no> --db ~/.speakerid --out <run>/engine

# soniox   (key read by soniox/ from ~/.config/soniox/credentials)
uv run --project soniox speakerid-soniox process <file> \
    --language <en|no> --db ~/.speakerid --out <run>/engine

# gemini   (GEMINI_API_KEY loaded from the env file at server start)
uv run --project gemini speakerid-gemini process <file> \
    --language <en|no> --db ~/.speakerid/people --out <run>/engine
```

Enrolment and database management shell out the same way: `speakerid enroll`,
`speakerid match`, `speakerid people rename|merge|delete`, and
`speakerid-gemini people add|rename|merge|delete`. The two `people.json` files are
read directly (display only); every write goes through a CLI — with one exception.

**Removing a single sample.** Neither CLI can: both offer only list / rename /
merge / delete of a whole person. ✗ Wrong on a confirmed prediction has to take
back exactly the sample that confirmation added, so `people.remove_sample` edits the
two `people.json` files itself, through a temporary file and a rename, exactly as
the CLIs write them. A person whose last sample is removed goes with it — a person
with no samples has no centroid to match against. (Verified: the Swift CLI reads a
file Python rewrote with identical output.)

## Storage

```
web/data/                      gitignored — recordings are confidential
  app.sqlite                   recordings, segments, speakers, labels
  recordings/<id>/
    original.<ext>             the uploaded bytes
    audio-16k.wav              16 kHz mono working audio; every clip is cut from it
    engine/                    the CLI's own output (result.json, transcript.md, …)
    engine.log                 everything the CLI printed — the status page tails it
    clips/SPEAKER_XX.wav       3–10 s, for listening and for gemini enrolment
    voice/SPEAKER_XX.wav       ≤60 s, for embedding enrolment and re-matching
    normalised.json            the engine's result in one common shape
  voice-samples/               a copy of the audio behind each enrolment made here
  attendees.json               optional: who the calendar says was in each meeting
```

Person identity is **not** stored here: it lives in the engines' own databases, so
the CLIs and the UI always agree. `web/data/voice-samples/` exists only so
`/people` can play back what an enrolment was made from — the local database keeps
embeddings, never audio, so samples enrolled before this app have no audio to play.

## Configuration

Copy `.env.example` to `web/.env` to override anything; every value has a working
default (`SPEAKERID_DB`, `SPEAKERID_GEMINI_DB`, `SPEAKERID_LOCAL_BIN`,
`SPEAKERID_SONIOX_PROJECT`, `SPEAKERID_GEMINI_PROJECT`,
`SPEAKERID_GEMINI_ENV_FILE`, `SPEAKERID_WEB_DATA`, `SPEAKERID_WEB_HOST/PORT`).

No API key is ever written into this directory, printed, or passed in argv: the
Soniox key is read by `soniox/` from `~/.config/soniox/credentials`, and the Gemini
key is loaded from `SPEAKERID_GEMINI_ENV_FILE` into the server process and inherited
by the subprocess. Only the *source* of a key is ever shown.

## Design notes and known limits

- **One worker.** Diarization, CoreML and the paid engines all want the machine to
  themselves, so recordings run strictly one at a time; uploads stream to disk and
  return immediately, and the rest queue. A server restart marks anything that was
  mid-flight `failed` instead of silently losing it.
- **"Wrong person?" retags the whole speaker**, not one turn: identity is a property
  of the diarization cluster, so renaming one turn's speaker renames all of them.
  That is also what enrols the voice.
- **The longest turn is not the best one to enrol from.** A stretch where someone is
  mostly quiet is still attributed to them, so picking the longest turns can fill the
  whole 60 s sample with near-silence and `speakerid enroll` then refuses it: "No
  speech detected in audio". Samples are now chosen by loudness × length, with the
  turns below `audio.VOICE_MIN_RMS` (and below 35 % of the speaker's own loudest
  turn) dropped first. A sample cut before that check is repaired on demand: an
  enrolment that fails for no speech re-cuts the sample and retries once, falling
  back to the review clip.
- **Clips are cut from the transcript, so a speaker with no transcribed turns has
  none of ours.** The diarizer can hear 10 s from someone the ASR never produced a
  word for. That speaker is exactly the kind the CLI cut a clip of its own for, so
  the app adopts the engine's clip — at processing time for new recordings, and at
  request time (`recordings.clip_for`) for everything already on disk.
- **Templates hot-reload, Python does not.** Jinja re-reads a changed template on the
  next request, so editing a template while the server runs feeds *new* HTML to *old*
  view code. That is how the picker once rendered as "( samples)" for every person:
  the running process was still passing a list of names to a macro expecting rows.
  Restart the server after touching anything under `src/`.
- **Re-scoring after an enrolment always uses the local embedding matcher**, even on
  a `gemini` run — `gemini` identifies by sending reference clips with the audio, so
  its own naming happens on the *next* run of that engine.
- **A `gemini` name below 0.90 confidence is a suggestion, not an answer.** It reports
  its own confidence and, measured against this database, says 0.95 when it is right and
  0.85 when it is guessing — at 0.85 it called an English pitch clip a Norwegian speaker.
  Under `engines.GEMINI_AUTO_CONFIDENCE` the name goes to the review screen instead of
  into the transcript, which is the same contract `local` and `soniox` offer with their
  0.70 auto / 0.65 suggest thresholds.
- **Prefer naming a voice from a `local` or `soniox` run.** `gemini`'s turn boundaries are
  its own estimate and can be coarse, so a voice sample cut from a `gemini` run may hold
  more than one person — and enrolling it would enrol the mixture. The name reaches all
  three databases whichever engine you name it on.
- **`noise`** hides a speaker from the transcript and the downloads (diarizers emit
  half-second phantom speakers); **`skip`** just leaves them unnamed.
- **Gemini timestamps are approximate** (the model is asked for them), so its clips
  are cut at roughly, not exactly, the right place. `local` and `soniox` timings come
  from the models themselves.
- Voice embeddings and reference clips are biometric data. Both databases live
  outside the repo, and `web/data/` is gitignored.
