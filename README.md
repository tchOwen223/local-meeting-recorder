# local-meeting-recorder

A meeting recorder for Apple Silicon Macs that keeps everything on the machine. It records your mic and the call audio as two separate tracks, writes a live transcript with speaker names in a browser page, and can write short notes every few minutes with a small local model. No bot joins the call and no audio leaves the Mac.

It works with any call app (Zoom, Meet, Teams, Discord) because it listens to the audio device, not the app, and it also records in-person meetings from the Mac's mic.

## How it works

```
your mic ──────────────┐
                       ├─ Silero VAD ─ Parakeet TDT 0.6B (MLX) ─ speaker matching ─ transcript
call audio (BlackHole) ┘    (speech segments)  or Whisper turbo      (ECAPA voice prints)    + notes every N min
```

- **Two tracks.** Your mic is always you; the call track (routed through [BlackHole](https://github.com/ExistentialAudio/BlackHole)) is everyone else. This avoids most speaker confusion and lets the recorder drop your own voice echoing back through the speakers.
- **Speech to text** with Parakeet TDT 0.6B v2 on MLX for English (fast, runs well on an M-series laptop), or Whisper large-v3-turbo on MLX for other languages (`--lang yue`, `--lang zh`, ...).
- **Speaker names.** Each speech segment gets a SpeechBrain ECAPA voice embedding. It is matched against optional voice prints you enrolled earlier and against profiles learned live during the call. Unknown voices show as "Speaker N" until someone says "I'm Priya" (names are checked against the profile's people list) or you pick the name on the page. Unknown voices that turn out to match a known person are merged automatically.
- **Notes.** Every few minutes, a local OpenAI-compatible model server (for example `mlx_lm.server` with Qwen3-4B) gets the new transcript plus the notes so far and returns what happened, decisions, to-dos and open questions. A final summary is written when you stop. This is off unless a model server is running or you pass `--own-llm`, to keep memory free for transcription.
- **Pause me.** A button that silences your track (the timeline keeps running), for when you're muted on the call and talking to someone in the room.

## Setup

Needs an Apple Silicon Mac, Python 3.12 and ffmpeg. [uv](https://docs.astral.sh/uv/) is the quickest way:

```sh
git clone https://github.com/tchOwen223/local-meeting-recorder && cd local-meeting-recorder
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
brew install ffmpeg && brew install --cask blackhole-2ch
```

Models (Parakeet, ECAPA, Silero, and Whisper if you use it) download from Hugging Face on first run.

For online calls, make the call audio reach BlackHole while you still hear it: in **Audio MIDI Setup**, create a Multi-Output Device with your headphones and "BlackHole 2ch", and pick it as the call app's speaker. The recorder reads "BlackHole 2ch" as the call track. Check the devices with `.venv/bin/python meetrec.py devices`.

## Use

```sh
.venv/bin/python meetrec.py start                         # online call: mic + BlackHole, opens http://127.0.0.1:8765
.venv/bin/python meetrec.py start --room                  # in-person meeting: mic only, every voice is told apart
.venv/bin/python meetrec.py start --hybrid                # some people next to you, others on the call
.venv/bin/python meetrec.py start --profile team-example --title "Weekly call"
.venv/bin/python meetrec.py start --lang yue              # Cantonese (switches to Whisper)
```

Or double-click `Start meeting recorder.command` / `Start in-person recorder.command` (the first run asks for microphone access for Terminal).

Stop with the page's Stop button, Ctrl-C, or by creating a file named `STOP` in the session folder. Each session gets a folder under `sessions/`:

| File | What |
|---|---|
| `mic.wav`, `others.wav` | the two tracks, 16 kHz mono |
| `transcript.jsonl`, `transcript.md` | one line per speaker turn, with times, labels and confidence |
| `summaries.md` | block notes, the running summary and the final notes |
| `speakers.json` | label to name mapping after renames |
| `live_prints.npz` | voices learned in this call (can be reused as prints) |

### Profiles

A profile in `profiles/<name>.json` sets who you are, who is expected, spelling fixes and the summary language:

```json
{
  "me": "Jordan",
  "people": ["Alex", "Priya", "Sam", "Jordan"],
  "aliases": { "Pria": "Priya" },
  "glossary": ["Orbit (our product)"],
  "replacements": { "or bit": "Orbit" },
  "prints": "enroll/prints.npz",
  "summary_every_min": 5,
  "summary_lang": "English",
  "asr": "parakeet"
}
```

### Voice prints (optional)

Put labelled clips in `enroll/clips/` with a `manifest.json` such as `[{"clip": "a1.wav", "spk": "Priya"}, ...]`, then run `meetrec.py enroll`. It writes `enroll/prints.npz` and prints a leave-one-out accuracy check. Only enroll people who agreed to it: voice prints are biometric data, and `.gitignore` keeps them out of the repo.

## Try it without a call

`examples/make_demo.sh` makes a short two-voice conversation with macOS text-to-speech and runs it through the recorder (`meetrec.py sim`). Output from a run on an M3 Pro:

```
00:05 Alex: Hi everyone, I'm Alex. Let's go through the launch checklist.
00:10 Alex: Thanks, Alex.
00:11 Sam: I'm Sam.
00:12 Speaker 2: The landing page is ready, but the sign-up form still needs testing on phones.
00:18 Alex: Okay, Sam, can you test the form on an iPhone and an Android phone by Friday?
00:23 Speaker 2: Yes, I'll do that by Friday, and I'll send the results to the group.
```

The words are right; two of the speaker labels are not ("Thanks, Alex" is Sam, and Sam's later lines stay "Speaker 2" because "I'm Sam" was too short to build a voice profile from). That is typical of the first minute of a call, and it improves as people talk longer or with enrolled prints.

## Limits

- Apple Silicon only (MLX). Parakeet is English only; Whisper covers other languages but is slower.
- Speaker names come from voice matching and can be wrong, especially for short turns, similar voices, and people sharing one microphone. Lines with low confidence are marked "(?)" in `transcript.md`.
- Overlapping speech on the same track is transcribed as one speaker.
- Notes need a local model server (about 2.5 GB of memory for Qwen3-4B 4-bit); on a 16-18 GB Mac running other heavy apps, leave them off and summarise the transcript afterwards.
- Recording other people may need their consent where you live. Tell people the call is being recorded.

## License

MIT
