# Recorder

A local recorder page, added after the export, captures new sessions through the Mac's own mic.

```sh
.venv/bin/python app/server.py        # then open http://127.0.0.1:8765 in Chrome
```

- **Training** shows the passage and logs every keydown/keyup (Backspace included) against the audio clock, so labels are exact rather than aligned after the fact.
- **Blind test** records audio only. The server discards any key or text fields for blind sessions.
- Browser echo cancellation, noise suppression and auto-gain are requested off; the page shows what the browser actually applied.
- Each session lands in `sessions/<id>/` as `audio.f32` (same raw format as `original/r12`), `audio.wav`, `meta.json`, and `check.json`.
- `app/check_capture.py` runs the archived `prep.py` onset detector on the new audio and reports how many logged keydowns have a detected peak, plus the key-to-audio clock offset.

The original decoding scripts are still hardcoded to recordings 12 and 13, and they do not decode these sessions yet.
