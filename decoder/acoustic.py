"""Acoustic half of the decoder: find keystroke sounds and say which key made them.

Generalises the archived experiment (original/prep.py, lab.py, learn.py) so it runs
on any recording, with no hand-picked event indices or word boundaries.

  1. onsets   - candidate sound peaks from the 1.8-13 kHz envelope (prep.py's detector)
  2. features - spectra and loudness envelopes around each peak, scaled per session
  3. presses  - a classifier separating real keydowns from releases, echoes and noise
  4. keys     - an ensemble classifier giving a probability for every key per press
"""
from dataclasses import dataclass, field
from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "original"))
from prep import env, filt  # noqa: E402  archived envelope + filter

import scipy.signal as s  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

SR = 48000
PRE, POST = 12, 60          # ms of audio kept around each peak
MATCH_MS = 25               # keydown <-> peak tolerance after offset correction
MIN_GAP_MS = 42             # two presses closer than this are one press (as in train.py)


@dataclass
class Recording:
    x: np.ndarray            # float32 mono 48 kHz
    p: np.ndarray            # peak times, ms
    e: np.ndarray            # high-band envelope, dB per ms
    l: np.ndarray            # low-band envelope, dB per ms
    X: np.ndarray = field(default=None)       # per-peak features, session-scaled


def load(path):
    path = Path(path)
    x = np.fromfile(path / "audio.f32" if path.is_dir() else path, "<f4")
    e, l = env(filt(x, 1800, 13000)), env(filt(x, 48, 190))
    p = s.find_peaks(e, distance=28, prominence=7, height=-55)[0]
    p = p[(p > PRE + 10) & (p < len(e) - POST - 10)]
    rec = Recording(x, p, e, l)
    rec.X = features(rec)
    return rec


def _spec(z, st, ln, step, lo, hi):
    d = z[:, 48 * (st + PRE):48 * (st + PRE + ln)]
    k = np.fft.rfft(d * np.hanning(d.shape[1]) ** .52, 2400)
    return 10 * np.log10(1e-8 + (np.abs(k[:, lo:hi]) ** 2).reshape(len(d), -1, step).mean(2))


def features(rec):
    p = rec.p
    z = rec.x[p[:, None] * 48 + np.arange(-PRE * 48, POST * 48)]
    blocks = []
    for args in [(1, 47, 2, 0, 30), (-4, 34, 3, 6, 81), (-5, 20, 6, 12, 162), (-4, 15, 12, 0, 480),
                 (-4, 10, 10, 0, 420), (1, 28, 20, 0, 480), (-4, 34, 4, 0, 400), (-4, 19, 20, 0, 580)]:
        f = _spec(z, *args)
        blocks += [f, f - f.mean(1, keepdims=True)]       # absolute and shape-only spectra
    H = np.stack([a[p[:, None] + np.arange(i, i + 5)].max(1)
                  for a in (rec.l, rec.e) for i in range(-10, 50, 5)], 1)   # loudness envelopes
    gaps = np.log1p(np.c_[np.r_[1000, np.diff(p)], np.r_[np.diff(p), 1000]])
    blocks += [H, rec.e[p][:, None], gaps]
    out = []
    for b in blocks:                                       # per-session scaling: removes mic gain / room
        b = StandardScaler().fit_transform(b).clip(-4, 4)
        out.append(b / np.sqrt(b.shape[1]))
    return np.column_stack(out).astype(np.float32)


def label_peaks(rec, keys):
    """Match logged keydowns (ms on the audio clock) to detected peaks.

    Estimates the constant browser-to-audio clock offset first, then assigns each
    keydown to its nearest free peak within MATCH_MS. Returns ({peak index: key}, offset).
    """
    downs = [k for k in keys if k.get("type", "down") == "down"]
    t = np.array([k["ms"] for k in downs], float)
    if not len(t) or not len(rec.p):
        return {}, 0.0
    offset = estimate_offset(rec.p, t)
    pairs = sorted((abs(rec.p[j] - t[i] - offset), i, j) for i in range(len(t))
                   for j in np.where(np.abs(rec.p - t[i] - offset) <= MATCH_MS)[0])
    used_k, used_p, lab = set(), set(), {}
    for _, i, j in pairs:
        if i not in used_k and j not in used_p:
            used_k.add(i); used_p.add(j); lab[int(j)] = norm_key(downs[i]["key"])
    return lab, offset


def estimate_offset(peaks, t, lo=-250, hi=250):
    """Typical delay (ms) from a logged keydown to its sound.

    Uses the mode of every peak-minus-keydown gap within (lo, hi), not the nearest
    peak: in fast typing the nearest peak is often a neighbouring key or a release,
    which dragged the old median estimate to +8 ms when the Mac's built-in mic
    actually lags the key events by ~58 ms.
    """
    rel = np.concatenate([peaks[(peaks > x + lo) & (peaks < x + hi)] - x for x in t]) if len(t) else []
    if not len(rel):
        return 0.0
    h = gaussian_filter1d(np.bincount((np.asarray(rel) - lo).astype(int), minlength=hi - lo).astype(float), 3)
    return float(h.argmax() + lo)


def norm_key(k):
    if k in ("Shift", "ShiftLeft", "ShiftRight"):
        return "⇧"
    if k == " ":
        return "␣"
    if k == "Backspace":
        return "⌫"
    return k.lower() if len(k) == 1 else k


class Model:
    """Press detector + key classifier trained on one or more labeled sessions."""

    def fit(self, recs, labels, min_examples=2):
        X = np.vstack([r.X for r in recs])
        is_press = np.concatenate([np.isin(np.arange(len(r.p)), list(lab)) for r, lab in zip(recs, labels)])
        ctx = np.vstack([_context(r) for r in recs])
        self.press = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                          random_state=0, n_jobs=-1).fit(np.c_[X, ctx], is_press)
        y = np.concatenate([[lab.get(i) for i in range(len(r.p))] for r, lab in zip(recs, labels)])
        keep = is_press & np.array([v is not None for v in y])
        counts = {k: (y[keep] == k).sum() for k in set(y[keep])}
        keep &= np.array([counts.get(v, 0) >= min_examples for v in y])
        Xk, yk = X[keep], y[keep].astype(str)
        self.classes = np.array(sorted(set(yk)))
        self.members = [
            LogisticRegression(C=1.4, max_iter=600).fit(Xk, yk),
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage=.6).fit(Xk, yk),
            ExtraTreesClassifier(n_estimators=400, random_state=1, n_jobs=-1).fit(Xk, yk),
        ]
        self._Xk, self._yk = Xk / np.linalg.norm(Xk, axis=1, keepdims=True), yk
        self.counts = {str(k): int(v) for k, v in counts.items()}
        return self

    def press_prob(self, rec):
        return self.press.predict_proba(np.c_[rec.X, _context(rec)])[:, 1]

    def key_prob(self, X):
        probs = [m.predict_proba(X) for m in self.members]
        # cosine nearest-neighbour vote, like the similarity kernels in learn.py
        sim = (X / np.linalg.norm(X, axis=1, keepdims=True)) @ self._Xk.T
        knn = np.stack([np.sort(sim[:, self._yk == c], 1)[:, -3:].mean(1) for c in self.classes], 1)
        probs.append(softmax(knn * 25, 1))
        P = np.exp(np.mean([np.log(p + 1e-4) for p in probs], 0))   # geometric mean of the ensemble
        return P / P.sum(1, keepdims=True)

    def decode(self, rec, threshold=.4):
        """Return selected press indices and a (presses x classes) probability matrix."""
        pp = self.press_prob(rec)
        order = np.argsort(-pp)
        chosen = []
        for j in order:
            if pp[j] < threshold:
                break
            if all(abs(rec.p[j] - rec.p[k]) >= MIN_GAP_MS for k in chosen):
                chosen.append(j)
        chosen = np.array(sorted(chosen), int)
        return chosen, pp[chosen], self.key_prob(rec.X[chosen]) if len(chosen) else np.zeros((0, len(self.classes)))


def _context(rec):
    """Loudness of each peak relative to its neighbours: releases follow presses and are quieter."""
    e = rec.e[rec.p]
    prev, nxt = np.r_[e[:1], e[:-1]], np.r_[e[1:], e[-1:]]
    dp, dn = np.r_[1000, np.diff(rec.p)], np.r_[np.diff(rec.p), 1000]
    return np.c_[e - prev, e - nxt, np.log1p(dp), np.log1p(dn)].astype(np.float32)


def load_session(d):
    d = Path(d)
    meta = json.loads((d / "meta.json").read_text())
    return load(d), meta
