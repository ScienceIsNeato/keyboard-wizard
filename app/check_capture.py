"""Capture quality check for a recorded session.

Runs the archived keystroke-onset detector from original/prep.py (same filters,
same find_peaks thresholds) on a new recording. For training sessions it also
compares detected peaks with the keydown times the browser logged, estimating
the constant clock offset between key events and audio.

Usage:  .venv/bin/python app/check_capture.py sessions/<id>
"""
from pathlib import Path
import json
import sys

import numpy as np
import scipy.signal as s

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "original"))
from prep import env, filt  # noqa: E402  (archived detector)

SR = 48000
WINDOW_MS = 40


def detect(x):
    e = env(filt(x, 1800, 13000))           # 1 ms frames, high band where key clicks live
    p = s.find_peaks(e, distance=28, prominence=7, height=-55)[0]
    return p, e


def check_session(d):
    d = Path(d)
    meta = json.loads((d / "meta.json").read_text())
    x = np.fromfile(d / "audio.f32", "<f4")
    p, e = detect(x)
    out = {"seconds": round(len(x) / SR, 2), "peaks": int(len(p)),
           "peak_db_median": round(float(np.median(e[p])), 1) if len(p) else None,
           "noise_floor_db": round(float(np.percentile(e, 20)), 1),
           "clipped_samples": int((np.abs(x) > 0.999).sum())}
    keys = [k for k in meta.get("keys", []) if k.get("type") == "down"]
    if keys and len(p):
        t = np.array([k["ms"] for k in keys])          # logged keydown, ms on the audio clock
        diffs = p[None, :] - t[:, None]                 # every peak minus every key
        nearest = diffs[np.arange(len(t)), np.abs(diffs).argmin(1)]
        close = nearest[np.abs(nearest) < 120]          # ignore keys with no peak nearby
        offset = float(np.median(close)) if len(close) else 0.0
        hit = (np.abs(p[None, :] - (t[:, None] + offset)) <= WINDOW_MS).any(1)
        out.update({"keydowns": len(t), "offset_ms": round(offset, 1),
                    "keys_with_peak": int(hit.sum()), "recall": round(float(hit.mean()), 3),
                    "extra_peaks": int(len(p) - hit.sum()),
                    "missed": [keys[i]["key"] for i in np.where(~hit)[0][:30]]})
    return out


if __name__ == "__main__":
    print(json.dumps(check_session(sys.argv[1]), indent=1))
