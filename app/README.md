# Recorder

> Personal use only, on your own typing. See the notice at the top of the [main README](../README.md) before using this.

A local recorder page, added after the export, captures new sessions through the Mac's own mic.

```sh
.venv/bin/python app/server.py        # then open http://127.0.0.1:8765 in Chrome
```

- **1. Training** shows the passage and logs every keydown/keyup (Backspace included) against the audio clock, so labels are exact rather than aligned after the fact.
- **2. Test runs** record audio only; you type in another app. The server discards any key or text fields for test runs. Click a test run to open its steps: **Decode**, optionally **Ask Claude**, **Lock guess**, then **Reveal & score**.
- Browser echo cancellation, noise suppression and auto-gain are requested off; the page shows what the browser actually applied.
- Each session lands in `sessions/<id>/` as `audio.f32` (same raw format as `original/r12`), `audio.wav`, `meta.json`, and `check.json`.
- `app/check_capture.py` runs the archived `prep.py` onset detector on the new audio and reports how many logged keydowns have a detected peak, plus the key-to-audio clock offset.

The original decoding scripts are still hardcoded to recordings 12 and 13, and they do not decode these sessions yet.

## Decoding

Install the one extra dependency: `.venv/bin/pip install -r requirements-app.txt`.

Open a test run and click **Decode**. It trains on every training session in `sessions/` and caches the model in `models/` until you add a new one. Then it decodes the blind audio:

1. finds candidate sounds with the archived detector,
2. picks real keypresses with a classifier trained on your logged keydowns,
3. scores every key for each press using an ensemble of logistic regression, LDA, extra trees and nearest neighbours,
4. splits words at spaces and matches each one against an 80k-word dictionary. A word's score is its acoustic likelihood plus its frequency, allowing one missed press or up to two extra sounds.

The decoder can't run after you reveal the original.

Benchmark (`.venv/bin/python -m decoder.bench`): train on archived recording 12, decode 13 blind. Raw keys reach 62.0% character similarity, against the archive's 58.4% with word breaks marked by hand. Dictionary decoding reaches 75.2% characters and 61% words. Settings were tuned on recording 12's third pass only (`decoder/tune.py`).

## Claude reading step (optional)

`.venv/bin/pip install -r requirements-app.txt`, then sign in once with `ant auth login` (or set `ANTHROPIC_API_KEY`).

After decoding a test run, click **Ask Claude**. The page sends only the decoder's evidence to `claude-opus-5-5`: the top 3 keys for each press and each word's dictionary options with their likelihoods. No audio is sent. The model returns the most likely sentence. Each read shows its token count and cost. **Personal context** (facts about the typist) is off by default. When it's on, the score partly measures knowing who typed.

Benchmark with the reading step: `.venv/bin/python -m decoder.bench --read`.

Measured on 2026-12-17 (12→13 blind, personal context off, one read): 80.0% characters and 73.2% words, from 2,557 input and 4,209 output tokens, $0.094, 50 s. Model output varies from run to run, so one read is a single sample.

## Quality checks

The capture check finds the key-to-sound delay from the most common gap between a logged keydown and nearby sounds. The Mac's built-in mic lags about 58 ms. An earlier version used each key's nearest sound. In fast typing that is often a neighbouring key, so half the training labels missed and decoding fell apart.

Decoding guards against bad input:
- **Training sessions** where under 60% of logged keys matched a sound are left out of the model, with a warning. Under 80%, they're used with a warning. If no session is usable, decoding is refused.
- **Test runs** get warnings when the number of keypresses found is far below (under 0.6×) or above (over 1.5×) what training predicts, when few spaces are found, or when key confidence is low.
- **The numbers and warnings** appear in Step 1 and are passed to the Claude reading step, so it knows when the evidence is weak.

The training section offers three passages (**New passage**). Each one uses every letter, the rare ones (j q x z k v) three or more times, plus apostrophes and commas. Once a training session hears 80% or more of its keys, the section shows **Complete** and collapses. Click the header to add more training.
