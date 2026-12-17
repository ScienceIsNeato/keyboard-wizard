"""Language half of the decoder: noisy-channel word decoding.

For each run of presses between spaces, every dictionary word is scored as

    log P(audio | word)  +  weight * log P(word)

where the acoustic term is the per-press key probabilities from acoustic.py,
allowing one missed press or one spurious press, and the prior is the word's
frequency from wordfreq. A word the dictionary can't explain better than the raw
letters is kept as raw letters (so 'rubberbabybuggybumpers' has a chance).
"""
from functools import lru_cache
from itertools import combinations
import re

import numpy as np
from wordfreq import top_n_list, zipf_frequency

SPACE, SHIFT, BACK = "␣", "⇧", "⌫"
PUNCT = ".,;:!?'"
LN10 = np.log(10)


class Params:
    prior_weight = 1.1       # weight on log10 word frequency, in nats per zipf unit
    miss_penalty = -3.0      # a letter the detector didn't hear
    extra_penalty = -1.0     # a sound that wasn't a letter: penalty + slope * P(press)
    extra_slope = -4.0
    max_extra = 2
    oov_zipf = 1.0           # prior given to a raw, out-of-dictionary string
    vocab = 80000


@lru_cache(1)
def vocabulary(n=Params.vocab):
    words = [w for w in top_n_list("en", n) if re.fullmatch(r"[a-z]+", w)]
    zipf = np.array([zipf_frequency(w, "en") for w in words])
    by_len = {}
    for w, z in zip(words, zipf):
        by_len.setdefault(len(w), ([], []))
        by_len[len(w)][0].append(w); by_len[len(w)][1].append(z)
    return {L: (ws, np.array(zs)) for L, (ws, zs) in by_len.items()}


def raw_text(P, classes):
    names = {SPACE: " ", SHIFT: "^", BACK: "⌫"}
    return "".join(names.get(str(c), str(c)) for c in classes[P.argmax(1)])


def _score_word_group(logp, ws_idx, n, m, skip_cost):
    """Acoustic log-likelihood of each candidate (rows of letter indices, length m) for n presses.

    m < n: some sounds weren't letters (release clicks, corrections). Skipping press i
    costs skip_cost[i], which is cheap when the press detector was unsure about it.
    m = n + 1: one letter wasn't heard.
    """
    best = np.full(len(ws_idx), -np.inf)
    if m == n + 1:
        for j in range(m):
            best = np.maximum(best, logp[np.arange(n), np.delete(ws_idx, j, 1)].sum(1))
        return best + Params.miss_penalty
    for skip in combinations(range(n), n - m):
        rows = np.delete(np.arange(n), skip)
        best = np.maximum(best, logp[rows, ws_idx].sum(1) + skip_cost[list(skip)].sum())
    return best


@lru_cache(None)
def _encoded(classes_key, m):
    classes = list(classes_key)
    ws, zs = vocabulary().get(m, ([], np.array([])))
    pos = {c: k for k, c in enumerate(classes)}
    ok = [all(ch in pos for ch in w) for w in ws]
    ws = [w for w, o in zip(ws, ok) if o]
    idx = np.array([[pos[ch] for ch in w] for w in ws], int).reshape(len(ws), m)
    return ws, zs[np.array(ok, bool)] if len(ok) else zs, idx


def candidates(Pw, classes, k=5, press=None):
    """Top-k (word, score) for one word's presses (rows of P), plus the raw reading."""
    n = len(Pw)
    press = np.ones(n) if press is None else np.asarray(press)
    skip_cost = Params.extra_penalty + Params.extra_slope * press
    logp = np.log(Pw + 1e-6)
    raw = "".join(classes[Pw.argmax(1)])
    raw_score = logp.max(1).sum() + Params.prior_weight * Params.oov_zipf * LN10
    out = [(raw, raw_score, "raw")]
    for m in range(max(1, n - Params.max_extra), n + 2):
        if m < 1:
            continue
        ws, zs, idx = _encoded(tuple(classes), m)
        if not ws:
            continue
        sc = _score_word_group(logp, idx, n, m, skip_cost) + Params.prior_weight * zs * LN10
        top = np.argsort(-sc)[:k]
        out += [(ws[t], float(sc[t]), "dict") for t in top]
    out.sort(key=lambda t: -t[1])
    seen, uniq = set(), []
    for w, s_, src in out:
        if w not in seen:
            seen.add(w); uniq.append((w, s_, src))
    return uniq[:k]


def _word(P, classes, letters, ids, k, press):
    """Best reading of presses `ids` as one word: Shift capitalises, Backspace deletes,
    trailing punctuation is peeled off, the rest is matched against the dictionary.
    Returns (text, score, alternatives) where score covers every press in `ids`."""
    best = classes[P[ids].argmax(1)]
    logbest = np.log(P[ids].max(1) + 1e-6)
    letters_ids, cap, side = [], False, 0.0
    for i, c, lb in zip(ids, best, logbest):
        if c == SHIFT:
            cap = True; side += lb
        elif c == BACK:
            side += lb
            if letters_ids:
                letters_ids.pop()
        else:
            letters_ids.append(i)
    trail = ""
    while letters_ids and classes[P[letters_ids[-1]].argmax()] in PUNCT:
        j = letters_ids.pop()
        trail = classes[P[j].argmax()] + trail
        side += np.log(P[j].max() + 1e-6)
    if not letters_ids:
        return trail, side - 3.0, None
    Pw = P[letters_ids][:, letters]
    Pw = Pw / Pw.sum(1, keepdims=True)
    cands = candidates(Pw, classes[letters], k, press[letters_ids])
    word = cands[0][0]
    if cap or word == "i":
        word = word[:1].upper() + word[1:]
    alt = {"chosen": word + trail, "raw": "".join(classes[P[ids].argmax(1)]),
           "keys": ["".join(classes[np.argsort(-P[i])[:3]]) for i in ids],
           "options": [{"word": w, "score": round(s_, 2), "source": src} for w, s_, src in cands]}
    return word + trail, cands[0][1] + side, alt


def decode_words(P, classes, k=5, press=None):
    """Return (text, [per-word alternatives]) from a presses x classes probability matrix.

    Words are split at presses whose best class is the spacebar: on the archived
    recordings P(space) is ~1.0 on real spaces, so a softer lattice only over-split.
    `press` is each press's detector confidence, used to price skipping it.
    """
    classes = np.asarray(classes)
    press = np.ones(len(P)) if press is None else np.asarray(press)
    letters = [j for j, c in enumerate(classes) if len(c) == 1 and c.isalpha()]
    best = classes[P.argmax(1)] if len(P) else []
    groups, cur = [], []
    for i, c in enumerate(best):
        if c == SPACE:
            groups.append(cur); cur = []
        else:
            cur.append(i)
    groups.append(cur)
    out, alts = [], []
    for ids in groups:
        if not ids:
            continue
        w, _, alt = _word(P, classes, letters, ids, k, press)
        if w:
            out.append(w)
        if alt:
            alts.append(alt)
    return " ".join(out), alts
