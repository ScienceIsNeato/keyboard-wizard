"""Benchmark: train on archived recording 12, decode recording 13 blind.

Recording 12's labels come from the archived alignment (exported once to
decoder/bench_keys12.json, in the same shape as the browser key log). Nothing
about recording 13 is used except its audio. Scored with the archive's score.py.

  .venv/bin/python -m decoder.bench          # acoustic + dictionary only (free)
  .venv/bin/python -m decoder.bench --read   # also run the Claude reading step (~cents)
"""
from pathlib import Path
import json
import sys
import time

from decoder.acoustic import load, label_peaks, Model
from decoder.language import raw_text, decode_words
from score import distance, words

ROOT = Path(__file__).resolve().parent.parent


def sim(ref, pred):
    return 1 - distance(ref, pred) / len(ref)


def wsim(ref, pred):
    return 1 - distance(words(ref), words(pred)) / len(words(ref))


def main():
    t0 = time.time()
    r12, r13 = load(ROOT / "original/r12"), load(ROOT / "original/r13")
    keys12 = json.loads((ROOT / "decoder/bench_keys12.json").read_text())
    lab12, off = label_peaks(r12, keys12)
    print(f"r12: {len(r12.p)} peaks, {len(lab12)}/{len(keys12)} keydowns matched, offset {off} ms")
    model = Model().fit([r12], [lab12])
    idx, pp, P = model.decode(r13)
    ref = (ROOT / "results/13-original.txt").read_text().strip()
    raw = raw_text(P, model.classes)
    print(f"r13: {len(r13.p)} peaks -> {len(idx)} presses (true text has ~{len(ref) + 4} keys)")
    print("\nRAW     ", raw)
    print(f"raw char similarity {sim(ref, raw):.1%} (archived, hand-segmented: 58.4%)")
    text, alts = decode_words(P, model.classes, press=pp)
    print("\nDECODED ", text)
    print(f"decoded char similarity {sim(ref, text):.1%} · word similarity {wsim(ref, text):.1%}")
    if "--read" in sys.argv:
        from decoder.reader import read
        r = read({"raw": raw, "words": alts})
        print("\nCLAUDE  ", r["text"])
        print(f"read char similarity {sim(ref, r['text']):.1%} · word similarity {wsim(ref, r['text']):.1%}"
              f" (archived chat: 96.4% / 90.2%)")
        print(f"{r['model']} · {r['input_tokens']} in / {r['output_tokens']} out tokens · ${r['cost_usd']:.3f}"
              " · personal context off")
    print(f"\n{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
