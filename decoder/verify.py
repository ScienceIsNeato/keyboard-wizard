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


def _align(P, press, classes, text):
    """Best alignment. Returns (score, keys, ops) where ops is a list of
    (op, press_index or None, key_index or None, cost), op in match/extra/typo/miss."""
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
    B = np.zeros((n + 1, m + 1), np.int8)       # 0 match, 1 extra, 2 typo, 3 miss
    D[0, 0] = 0.0
    D[0, 1:] = np.cumsum(miss); B[0, 1:] = 3
    typo = np.full(n, -np.inf)
    if back is not None:
        typo[1:] = logp[1:, back] + Fit.typo
    for i in range(1, n + 1):
        row = D[i - 1]
        ex = row + skip[i - 1]
        ma = np.full(m + 1, -np.inf); ma[1:] = row[:-1] + emit[i - 1]
        ty = D[i - 2] + typo[i - 1] if i >= 2 else np.full(m + 1, -np.inf)
        stack = np.stack([ma, ex, ty]); b = stack.argmax(0); cur = stack.max(0)
        for j in range(1, m + 1):                       # misses chain along the row
            v = cur[j - 1] + miss[j - 1]
            if v > cur[j]:
                cur[j] = v; b[j] = 3
        D[i] = cur; B[i] = b
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        b = B[i, j]
        if b == 0:
            ops.append(("match", i - 1, j - 1, emit[i - 1, j - 1])); i -= 1; j -= 1
        elif b == 1:
            ops.append(("extra", i - 1, None, skip[i - 1])); i -= 1
        elif b == 2:
            ops.append(("typo", i - 1, None, typo[i - 1])); ops.append(("typo", i - 2, None, 0.0)); i -= 2
        else:
            ops.append(("miss", None, j - 1, miss[j - 1])); j -= 1
    return float(D[n, m]), keys, ops[::-1]


def fit(P, press, classes, text):
    """Log-likelihood of the presses given that `text` was typed (best alignment)."""
    return _align(P, press, classes, text)[0]


def word_fit(P, press, classes, text):
    """Per-word breakdown of the best alignment: for each word, its cost, the best cost
    any keys could get on the same presses, and what the sound heard there."""
    classes = list(classes)
    score, keys, ops = _align(P, press, classes, text)
    # which character each key came from (Shift belongs to the next character)
    owner, c = [], 0
    for ch in text:
        if ch.isupper() and SHIFT in classes:
            owner.append(c)
        owner.append(c); c += 1
    word_of, w = [], 0
    for ch in text:
        word_of.append(w if ch != " " else -1)
        if ch == " ":
            w += 1
    words = text.split(" ")
    best = np.log(np.asarray(P).max(1) + 1e-6)
    out = [{"word": wd, "cost": 0.0, "best": 0.0, "presses": []} for wd in words]
    cur = 0
    for op, i, j, cost in ops:
        if j is not None:
            wi = word_of[owner[j]]
            if wi >= 0:
                cur = wi
            elif op == "match":                 # the space itself: not part of a word
                continue
        if 0 <= cur < len(out):
            out[cur]["cost"] += cost
            if i is not None:
                out[cur]["best"] += best[i]; out[cur]["presses"].append(i)
    for o in out:
        o["deficit"] = round(o["best"] - o["cost"], 1)
        o["heard"] = " ".join("".join(classes[k] for k in np.argsort(-np.asarray(P)[i])[:3]) for i in o["presses"])
        o["cost"] = round(o["cost"], 1); o["best"] = round(o["best"], 1)
    return score, out


def rank(P, press, classes, candidates, lm_weight=None):
    """candidates: [(text, plausibility 0-1)]. Returns them best-first with scores."""
    w = Fit.lm_weight if lm_weight is None else lm_weight
    out = []
    for text, p in candidates:
        a = fit(P, press, classes, text)
        out.append({"text": text, "plausibility": p, "acoustic": round(a, 2),
                    "score": round(a + w * np.log(max(p, 1e-3)), 2)})
    return sorted(out, key=lambda c: -c["score"])
