"""Tune decoder settings on recording 12 only: train on passes 1-2, decode pass 3.

Recording 13 is never touched here, so the 13 benchmark stays blind.
  .venv/bin/python -m decoder.tune
"""
from dataclasses import replace
from itertools import product
from pathlib import Path
import json

import numpy as np

from decoder.acoustic import load, label_peaks, Model
from decoder.language import decode_words, raw_text, Params
from score import distance, words

ROOT = Path(__file__).resolve().parent.parent


def split_12():
    r12 = load(ROOT / "original/r12")
    keys = json.loads((ROOT / "decoder/bench_keys12.json").read_text())
    lab, _ = label_peaks(r12, keys)
    cut = sorted(k["ms"] for k in keys)[int(len(keys) * 2 / 3)] - 300
    def sub(mask):
        ix = np.where(mask)[0]
        pos = {int(i): n for n, i in enumerate(ix)}
        return replace(r12, p=r12.p[ix], X=r12.X[ix]), {pos[i]: v for i, v in lab.items() if i in pos}
    return sub(r12.p < cut), sub(r12.p >= cut)


def main():
    (tr, ltr), (te, _) = split_12()
    model = Model().fit([tr], [ltr])
    ref = [p for p in (ROOT / "results/12-training.txt").read_text().strip().split("\n") if p.strip()][2].strip()
    best = None
    for th in (.4, .5, .6):
        _, pp, P = model.decode(te, th)
        raw = raw_text(P, model.classes)
        for w, miss, extra in product((.55, .8, 1.1, 1.5), (-3, -4.5), (-1, -2.5, -4)):
            Params.prior_weight, Params.miss_penalty, Params.extra_penalty = w, miss, extra
            text, _ = decode_words(P, model.classes, press=pp)
            c = 1 - distance(ref, text) / len(ref)
            wd = 1 - distance(words(ref), words(text)) / len(words(ref))
            if best is None or wd + c > best[0]:
                best = (wd + c, th, w, miss, extra, c, wd, text, 1 - distance(ref, raw) / len(ref))
    _, th, w, miss, extra, c, wd, text, rc = best
    print(f"best on 12 pass 3: threshold={th} prior_weight={w} miss={miss} extra={extra}")
    print(f"raw char {rc:.1%} -> decoded char {c:.1%}, word {wd:.1%}\n{text}")


if __name__ == "__main__":
    main()
