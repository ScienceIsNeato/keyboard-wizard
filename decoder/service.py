"""Decode a blind session using every usable training session recorded so far.

The trained model is cached in models/ keyed by the set of training sessions,
so it is rebuilt only when a new training session appears.

Quality gates (the lesson of the 58 ms offset bug, where half the labels were
wrong and nothing stopped the pipeline):
  - a training session whose keys mostly didn't match a sound is left out;
  - if no training session is usable, decoding is refused;
  - a test run with far fewer presses than training predicts gets a warning.
The quality numbers travel with the decode, to the page and to the reading step.
"""
from pathlib import Path
import hashlib
import json
import pickle


import numpy as np

from decoder.acoustic import load, label_peaks, Model
from decoder.language import raw_text, decode_words

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "models"
MIN_MATCH = 0.60       # below this a training session is excluded
GOOD_MATCH = 0.80      # below this it is used, with a warning
MODEL_VERSION = 2      # bump when labeling or features change, to invalidate cached models


def training_sessions(sessions):
    out = []
    for d in sorted(Path(sessions).iterdir()):
        meta_path = d / "meta.json"
        if not (meta_path.exists() and (d / "audio.f32").exists()):
            continue
        meta = json.loads(meta_path.read_text())
        if meta.get("mode") == "training" and any(k.get("type") == "down" for k in meta.get("keys", [])):
            out.append(d)
    return out


def get_model(sessions):
    train = training_sessions(sessions)
    if not train:
        raise ValueError("record at least one training session first")
    key = hashlib.sha1(f"v{MODEL_VERSION}|".encode() + "|".join(d.name for d in train).encode()).hexdigest()[:12]
    path = CACHE / f"{key}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    recs, labels, report = [], [], []
    for d in train:
        rec = load(d)
        keys = json.loads((d / "meta.json").read_text())["keys"]
        downs = sum(k.get("type") == "down" for k in keys)
        lab, offset = label_peaks(rec, keys)
        match = len(lab) / max(1, downs)
        used = match >= MIN_MATCH
        report.append({"id": d.name, "keydowns": downs, "labeled_presses": len(lab), "offset_ms": offset,
                       "match_rate": round(match, 3), "press_ratio": round(len(lab) / max(1, len(rec.p)), 3),
                       "used": used})
        if used:
            recs.append(rec); labels.append(lab)
    if not recs:
        worst = ", ".join(f"{t['id']}: {t['match_rate']:.0%}" for t in report)
        raise ValueError(f"no usable training session: too few logged keys matched a sound ({worst}). "
                         "Check the mic and record training again.")
    model = Model().fit(recs, labels)
    model.trained_on = report
    CACHE.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(model))
    return model


def quality(model, rec, idx, P):
    used = [t for t in model.trained_on if t["used"]]
    warnings = []
    for t in model.trained_on:
        if not t["used"]:
            warnings.append(f"Training {t['id']} was left out: only {t['match_rate']:.0%} of its keys matched a sound.")
        elif t["match_rate"] < GOOD_MATCH:
            warnings.append(f"Training {t['id']}: only {t['match_rate']:.0%} of keys matched a sound, so its labels are shaky.")
    ratio = sum(t["labeled_presses"] for t in used) / max(1, sum(t["labeled_presses"] / max(t["press_ratio"], 1e-6) for t in used))
    expected = int(round(ratio * len(rec.p)))
    if expected and len(idx) < 0.6 * expected:
        warnings.append(f"Found only {len(idx)} keypresses where training suggests about {expected}. "
                        "Many keys may be missing; the mic, its position or the room may differ from training.")
    if expected and len(idx) > 1.5 * expected:
        warnings.append(f"Found {len(idx)} keypresses where training suggests about {expected}. "
                        "Extra sounds (other noise, a different keyboard or mic) may be read as keys.")
    classes = list(model.classes)
    if "␣" in classes and len(P) >= 20:
        train_space = model.counts.get("␣", 0) / max(1, sum(model.counts.values()))
        test_space = float((P.argmax(1) == classes.index("␣")).mean())
        if test_space < 0.4 * train_space:
            warnings.append(f"Very few word breaks found ({test_space:.0%} of presses are spaces vs "
                            f"{train_space:.0%} in training). The spacebar isn't being recognised.")
    conf = float(P.max(1).mean()) if len(P) else 0.0
    if conf < 0.35:
        warnings.append(f"Key guesses are low-confidence (average {conf:.0%}). Expect many wrong letters.")
    match = sum(t["labeled_presses"] for t in used) / max(1, sum(t["keydowns"] for t in used))
    return {"training_match_rate": round(match, 3), "training_keys": sum(t["labeled_presses"] for t in used),
            "presses_found": int(len(idx)), "presses_expected": expected,
            "mean_key_confidence": round(conf, 3), "warnings": warnings}


PAUSE_MS = 1000      # a gap this long splits the recording into separate clusters
DROP_MAX = 5         # an edge cluster this small with no space is dropped as not typing
MAIN_MIN = 20        # clusters before the first (after the last) cluster this big are flagged


def edge_labels(t_ms, P, classes):
    """Label each press '' (typing), 'edge' (near the start/end, may be app switching or
    clicks) or 'drop' (almost certainly not typing: a small cluster with no space, cut off
    from the typing by a pause, at the very start or end of the recording)."""
    n = len(t_ms)
    labels = [""] * n
    if n == 0:
        return labels
    space = list(classes).index("␣") if "␣" in list(classes) else None
    cuts = [0] + [i + 1 for i in range(n - 1) if t_ms[i + 1] - t_ms[i] > PAUSE_MS] + [n]
    segs = [list(range(a, b)) for a, b in zip(cuts, cuts[1:])]
    main = [k for k, sg in enumerate(segs) if len(sg) >= MAIN_MIN]
    if not main:
        return labels

    def has_space(sg):
        return space is not None and any(P[i].argmax() == space for i in sg)
    first, last = main[0], main[-1]
    for order in (range(first), range(len(segs) - 1, last, -1)):     # walk in from each edge
        dropping = True
        for k in order:
            sg = segs[k]
            dropping = dropping and len(sg) <= DROP_MAX and not has_space(sg)
            label = "drop" if dropping else "" if has_space(sg) else "edge"
            for i in sg:
                labels[i] = label
    return labels


def press_detail(rec, idx, pp, P, classes, top=4, labels=None):
    """Per-press evidence like the archived session's: time gap, loudness, detector
    confidence and the top keys with probabilities."""
    t = rec.p[idx].astype(int)
    out = []
    for n, (i, ti) in enumerate(zip(range(len(idx)), t)):
        order = np.argsort(-P[i])[:top]
        out.append({"t_ms": int(ti), "gap_ms": int(ti - t[n - 1]) if n else None,
                    "db": round(float(rec.e[min(ti, len(rec.e) - 1)]), 1), "press": round(float(pp[i]), 2),
                    "keys": [[str(classes[k]), round(float(P[i, k]), 3)] for k in order],
                    "flag": (labels[i] if labels else "")})
    return out


def decode_session(d, sessions):
    return decode_recording(get_model(sessions), load(d))


def decode_recording(model, rec):
    idx, pp, P = model.decode(rec)
    labels = edge_labels(rec.p[idx], P, model.classes)
    keep = [i for i, lab in enumerate(labels) if lab != "drop"]
    text, alts = decode_words(P[keep], model.classes, press=pp[keep])
    return {"text": text, "raw": raw_text(P[keep], model.classes), "presses": int(len(idx)),
            "dropped": int(len(idx) - len(keep)),
            "peaks": int(len(rec.p)), "words": alts, "trained_on": model.trained_on,
            "key_counts": model.counts, "quality": quality(model, rec, idx, P),
            "press_detail": press_detail(rec, idx, pp, P, model.classes, labels=labels)}
