"""Decode a blind session using every training session recorded so far.

The trained model is cached in models/ keyed by the set of training sessions,
so it is rebuilt only when a new training session appears.
"""
from pathlib import Path
import hashlib
import json
import pickle

from decoder.acoustic import load, label_peaks, Model
from decoder.language import raw_text, decode_words

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "models"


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
    key = hashlib.sha1("|".join(d.name for d in train).encode()).hexdigest()[:12]
    path = CACHE / f"{key}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    recs, labels, report = [], [], []
    for d in train:
        rec = load(d)
        lab, offset = label_peaks(rec, json.loads((d / "meta.json").read_text())["keys"])
        recs.append(rec); labels.append(lab)
        report.append({"id": d.name, "labeled_presses": len(lab), "offset_ms": offset})
    model = Model().fit(recs, labels)
    model.trained_on = report
    CACHE.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(model))
    return model


def decode_session(d, sessions):
    model = get_model(sessions)
    rec = load(d)
    idx, pp, P = model.decode(rec)
    text, alts = decode_words(P, model.classes, press=pp)
    return {"text": text, "raw": raw_text(P, model.classes), "presses": int(len(idx)),
            "peaks": int(len(rec.p)), "words": alts, "trained_on": model.trained_on,
            "key_counts": model.counts}
