# Keyboard audio experiment

> **Personal, educational use only.** This project records keyboard sounds and tries to reconstruct the typed text. It exists to explore how much information ordinary sounds leak. Use it only on **your own typing**, on **your own devices**, with your own recordings. Using it to capture anyone else's keystrokes — corporate espionage, covert surveillance, or any other nefarious purpose — is **strictly forbidden**.
>
> - **Do not** use it to record, monitor or reconstruct anyone else's typing without their explicit, informed consent. Covertly capturing someone's keystrokes can violate wiretapping, eavesdropping, computer-misuse and privacy laws, as well as workplace and school policies.
> - **Do not** use it to obtain passwords, PINs, messages or any other information you aren't entitled to, or for surveillance, harassment, or any unlawful or harmful purpose.
> - **Never type real secrets** (passwords, keys, card numbers, private messages) during training or test runs. Recordings are saved unencrypted in `sessions/`.
> - The optional Claude reading step sends decoded letters (never audio) to Anthropic's API under your own account.
> - This software is provided as is, without warranty of any kind. You are solely responsible for how you use it and for complying with the laws that apply to you.
>
> The recorder app (record, decode, score) is documented in [app/README.md](app/README.md). Everything below describes the original exported experiment.

Three recordings, two blind guesses, one trained acoustic run. The archive contains the original sound, decoded audio, source files and transcripts. The recordings are of a keyboard typing neutral test phrases. The audio files and their embedded metadata are unchanged from the original run.

## First look

Open `results/13-raw.txt`, `results/13-guess.txt` and `results/13-original.txt` side by side. The first is the software output, the second is the interpretation committed in chat before the reveal, and the third is what I typed.

From the extracted folder in Terminal, these commands use only Python's standard library.

```sh
python3 score.py --verify
python3 score.py
```

## Replay on a Mac

Use Python 3.12. If using Homebrew and missing the prerequisites, run `brew install python@3.12 ffmpeg`. FFmpeg is needed only for the full rebuild.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py
python replay.py --rebuild
```

The first replay uses the saved arrays. The rebuild decodes all three recordings and reruns the analysis in a temporary folder. It checks the raw string for 13 and the validation count for 12, then removes the temporary files. Both commands leave the archive intact. No microphone, network service or API key is needed for replay after installing dependencies.

I tested the rebuild on Linux with Python 3.12.16, FFmpeg 7.1.6 and the scientific packages pinned in requirements.txt. It reproduced both checks. I have not run it on macOS. Audio decoder and numerical library differences may affect the result. The saved arrays preserve the original run.

## Results

| Comparison | Character edits | Character similarity | Word edits |
| --- | ---: | ---: | ---: |
| 11, untrained guess | 125 / 171 | 26.9% | 35 / 37 |
| 13, acoustic output | 104 / 250 | 58.4% | 38 / 41 |
| 13, interpretation in chat | 9 / 250 | 96.4% | 4 / 41 |

Similarity is one minus Levenshtein edit distance divided by reference length. The character comparison includes spaces, punctuation and case. The raw output uses ^ for Shift and has no apostrophe class. The word comparison ignores periods, commas and case. Expanding each of two contractions to two words costs one substitution and one insertion per contraction. That leaves 39 original words matched in sequence out of 41.

The 96.4% figure measures one language-assisted guess. I used acoustic predictions, alternative letters, timing, English context and some general prior knowledge about the typist. The local code reproduces the noisy string. The interpretation is preserved as text. There is no saved language model or automatic correction stage.

On recording 12 the first two repetitions supplied the labels for the third-pass check. Eight of 39 raw words matched exactly. This was a repeated paragraph with recording-specific boundaries. The pipeline also uses unlabeled features from the evaluation audio during normalization. These results do not estimate accuracy on a different session, keyboard or typist. The pasted texts describe the final strings and omit any deleted keystrokes.

## Archive map

- `recordings/` holds the three M4A inputs, numbered in original order.
- `results/` holds both blind guesses and references, all three training passages with their typos, the raw string, two review CSVs and the score report. The CSV for 13 pairs 41 estimated slots with the revealed words in order. Times mark selected peaks in milliseconds. The pairing was added after the reveal.
- `original/` contains all 30 original Python files and all 25 generated data and plot files, with original relative paths. Only temporary Python caches and workspace configuration were excluded. Use a copy if running the early exploratory scripts directly, as some overwrite arrays in their working directory.
- `score.py`, `replay.py`, `requirements.txt` and `SHA256SUMS` are export helpers. The manifest covers every packaged file except itself.

### Original file guide

| Files in original/ | Contents |
| --- | --- |
| raw, r12, r13 | Little-endian float32 mono PCM, 48 kHz, for 11, 12 and 13 |
| a.py through t.py (single letters), cl.py, cl2.py, step.py, view.py, view2.py | Exploratory work on 11, including manual groupings |
| c0–c2 and m0–m2 NPY files, v.png, v2.png | Similarity matrices and plots for 11 |
| prep.py, lab.py, dat.py, sg.py, brief.py | Event and feature analysis for 12 and 13 |
| sim.py, chunks.py, train.py, check.py, learn.py | Recording-specific segmentation, alignment, fitting and evaluation |
| blind.py, look.py | Inspection of guesses on 13 |
| pt12, pt13, f12, f13 NPZ files | Event and feature data |
| sq0–sq5, press, T NPY files | Intermediate comparisons and event scores |
| models2.npy, models3.npy | Six sets of prediction scores per event after two or three repetitions. Fitted estimator objects were never serialized. |

The original scripts contain fixed event indices, word boundaries and manual choices specific to these three files. The replay is a reproduction of this experiment.
