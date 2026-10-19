# Just Notes

Meeting and voice notes in Nepali, English or a mix of both, made on your own Mac. Record, get a
transcript, then short notes: a summary, key points, decisions and action items. Later: hear
your notes read in your own voice.

Status: early development, not released.

## Run the tests

```bash
uv sync
uv run pytest -q
```

## Where things come from

The speech and AI pieces are copied from [Just Talk](https://github.com/sahasbelbase/JustTalk):
Kriti (offline Nepali), Apple speech, pause splitting, Mixed Nepali + English routing, the
on-device model and CAM++ speaker embeddings. If Just Talk is installed, Just Notes reads its
downloaded models (read only) instead of downloading them again.
