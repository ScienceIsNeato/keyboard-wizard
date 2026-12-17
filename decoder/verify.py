"""Acoustic check of whole candidate sentences: "Claude guesses, acoustics decide".

A candidate sentence is turned into the keys it would take to type it (Shift before
capitals, spaces, punctuation), then aligned against the decoded presses with a
dynamic program, like edit distance but in log-probabilities:

  match      press i was key j            log P(key j | press i)
  extra      press i wasn't a typed key   cheap when the press detector was unsure
  typo       press i + ⌫ at press i+1     a slip the typist corrected
  miss       key j was never heard        fixed penalty (smaller for Shift)

The best path's total is how well the sentence fits the sound. Every candidate is
aligned against the same presses, so totals compare directly.
"""
import numpy as np

from decoder.language import Params, SPACE, SHIFT, BACK


class Fit:
    miss = -3.0              # a key the sentence needs but no sound supports
    miss_shift = -1.0        # Shift is quiet and capitalisation is a guess anyway
    unknown = -3.0           # a key never seen in training (digits, maybe apostrophe)
    typo = -2.0              # a wrong key followed by Backspace
    lm_weight = 1.0          # weight on Claude's log-plausibility; tuned in decoder/tune_verify.py


def keys_for(text, classes):
    """Key sequence for typing `text`; None marks a key the model never learned."""
    pos = {c: k for k, c in enumerate(classes)}
    out = []
    for ch in text:
        if ch == " ":
            k = SPACE
        elif ch.isupper():
            if SHIFT in pos:
                out.append(pos[SHIFT])
            k = ch.lower()
        else:
            k = ch
        out.append(pos.get(k))
    return out


def fit(P, press, classes, text):
    """Log-likelihood of the presses given that `text` was typed (best alignment)."""
    classes = list(classes)
    logp = np.log(np.asarray(P) + 1e-6)
    press = np.asarray(press)
    skip = Params.extra_penalty + Params.extra_slope * press
    back = classes.index(BACK) if BACK in classes else None
    shift = classes.index(SHIFT) if SHIFT in classes else None
    keys = keys_for(text, classes)
    n, m = len(logp), len(keys)
    miss = np.array([Fit.miss_shift if k == shift else Fit.miss for k in keys])
    emit = np.full((n, m), Fit.unknown)
    for j, k in enumerate(keys):
        if k is not None:
            emit[:, j] = logp[:, k]
    D = np.full((n + 1, m + 1), -np.inf)
    D[0, 0] = 0.0
    D[0, 1:] = np.cumsum(miss)
    for i in range(1, n + 1):
        row = D[i - 1]
        cur = np.full(m + 1, -np.inf)
        cur[0] = row[0] + skip[i - 1]
        cur[1:] = np.maximum(row[1:] + skip[i - 1], row[:-1] + emit[i - 1])
        if back is not None and i >= 2:
            cur = np.maximum(cur, D[i - 2] + logp[i - 1, back] + Fit.typo)
        for j in range(1, m + 1):                       # misses chain along the row
            v = cur[j - 1] + miss[j - 1]
            if v > cur[j]:
                cur[j] = v
        D[i] = cur
    return float(D[n, m])


def rank(P, press, classes, candidates, lm_weight=None):
    """candidates: [(text, plausibility 0-1)]. Returns them best-first with scores."""
    w = Fit.lm_weight if lm_weight is None else lm_weight
    out = []
    for text, p in candidates:
        a = fit(P, press, classes, text)
        out.append({"text": text, "plausibility": p, "acoustic": round(a, 2),
                    "score": round(a + w * np.log(max(p, 1e-3)), 2)})
    return sorted(out, key=lambda c: -c["score"])
