# Simulated meetings

Scripted meetings in English, Nepali and mixed Nepali + English, voiced with distinct neural voices, run through
the app's real recording path (the same engines and the same 1.5 s feeding as the recording screen), and scored
against the script.

```bash
# 1. Voice the scripts (needs internet once; only the scripted text is sent to Microsoft's voices, cached after)
uv run --with edge-tts python lab/simulate/make_audio.py

# 2. Run them through the app and score (offline)
uv run python lab/simulate/run.py                 # app default setting: "Nepali and English"
uv run python lab/simulate/run.py --lang meeting  # each meeting in its own language setting

# 3. Notes from those transcripts, checked against each script's decisions and action items (needs a notes model)
uv run python lab/simulate/notes_check.py --variant room
```

Output goes to `~/Documents/JustNotes-lab/sim/`: per meeting a `clean.wav` and a `room.wav` (background noise and a
little echo), `truth.json` (who said what, when), a `*.result.json` per run, and `report.md` with the table and every
turn as said vs. as heard.

Scores: WER (words wrong, for English and mixed), CER (characters wrong, the fair score for Nepali), share of speech
time given to the right person, speakers found vs. real, live speed (processing time / meeting length; under 1.0
keeps up while recording) and the wait after Stop.

Add a meeting: a new `meetings/<id>.json` with `speakers` (name to voice), `turns` and `expected` decisions and
action items (for checking notes once a notes model is set up). Voices: `edge-tts --list-voices`
(ne-NP-SagarNeural, ne-NP-HemkalaNeural, hi-IN-*, en-IN-*, en-US-*, en-GB-*).

The edge-tts voices are for testing only: they are not licensed to ship in the product.
