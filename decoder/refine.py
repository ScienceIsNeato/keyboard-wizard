"""Back-and-forth reading: Claude proposes, the acoustic model checks, Claude revises.

Round 1: Claude proposes candidate sentences from the decoder's evidence.
Each later round: the best-fitting candidates go back to Claude with a per-word
report (how badly each word fits the sound, and which keys the sound actually
heard there), and Claude proposes revised candidates. The final answer is the
candidate, from any round, with the best acoustic fit plus a small weight on
Claude's own plausibility.

One conversation, so Claude keeps its earlier reasoning; each round is one call.
"""
import re

import anthropic
import numpy as np

from decoder import verify
from decoder.reader import MODEL, PRICE_IN, PRICE_OUT, SYSTEM, build_prompt

ROUNDS = 3
PER_ROUND = 12
LM_WEIGHT = 2.0          # nats per unit of log-plausibility; tuned on revealed runs
SHOW = 3                 # candidates reported back each round

FIRST = """Don't commit to one answer yet. Give {n} distinct candidate reconstructions that fit
the evidence, best first. Vary them where the evidence is uncertain; keep them the same where it
is clear. Give each a probability that it is exactly what was typed.

An acoustic model will check every candidate against the recording and report back, word by
word, where each fits the sound badly. You'll then get to revise.

Reply with lines of the form <candidate p="0.25">text</candidate> and nothing else."""

FEEDBACK = """Acoustic check of your best-fitting candidates so far. "fit" is the log-likelihood of the
recording given the sentence (higher is better; a difference of 5 or more is meaningful).
For each word: "off by" is how much worse it fits its sounds than the best possible keys
would (0 = perfect; over ~6 means the sound probably isn't that word), and "heard" is the
top-3 keys for each sound assigned to it.

{report}

Propose {n} revised candidates. Keep words that fit well. For words that fit badly,
look at the heard keys and find English that matches them: a rarer word, a name, a
number, a typo the person left in, or a different word split. Words with too many or too
few sounds assigned often mean the boundary with a neighbour is wrong. Stay plausible as
English, but let the sound overrule fluency.

Reply with lines of the form <candidate p="0.25">text</candidate> and nothing else."""


def _report(P, press, classes, ranked):
    blocks = []
    for n, c in enumerate(ranked, 1):
        _, words = verify.word_fit(P, press, classes, c["text"])
        lines = [f"Candidate {n} (fit {c['acoustic']:.1f}): {c['text']}"]
        for w in words:
            flag = "  <-- poor fit" if w["deficit"] > 6 else ""
            lines.append(f"  {w['word']!r}: off by {w['deficit']:.1f}; heard {w['heard'] or '(no sounds)'}{flag}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _parse(text):
    return [(t.strip(), float(p)) for p, t in
            re.findall(r'<candidate p="([0-9.]+)">(.*?)</candidate>', text, re.S) if t.strip()]


def refine(decoded, P, press, classes, context=None, rounds=ROUNDS, effort="high", client=None,
           lm_weight=LM_WEIGHT, log=None):
    client = client or anthropic.Anthropic()
    classes = list(classes)
    system = SYSTEM.replace("Reply with the reconstruction only, inside <text></text> tags.", "")
    messages = [{"role": "user", "content": build_prompt(decoded, context) + "\n\n" + FIRST.format(n=PER_ROUND)}]
    pool, history, tok_in, tok_out = {}, [], 0, 0
    model_used, request_ids = MODEL, []
    for rnd in range(1, rounds + 1):
        response = client.beta.messages.create(
            model=MODEL, max_tokens=16000, system=system,
            thinking={"type": "adaptive"}, output_config={"effort": effort},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=messages,
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("the model declined this request")
        tok_in += response.usage.input_tokens; tok_out += response.usage.output_tokens
        model_used = response.model; request_ids.append(response._request_id)
        out = "".join(b.text for b in response.content if b.type == "text")
        cands = _parse(out)
        if not cands:
            raise RuntimeError(f"no candidates in round {rnd}")
        for text, p in cands:
            if text not in pool:
                pool[text] = {"text": text, "plausibility": p, "round": rnd,
                              "acoustic": round(verify.fit(P, press, classes, text), 2)}
        ranked = sorted(pool.values(), key=lambda c: -c["acoustic"])
        history.append({"round": rnd, "candidates": len(cands), "best_fit": ranked[0]["acoustic"],
                        "best_text": ranked[0]["text"]})
        if log:
            log(f"round {rnd}: {len(cands)} candidates, best fit {ranked[0]['acoustic']:.1f}: {ranked[0]['text'][:90]}")
        if rnd == rounds:
            break
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": FEEDBACK.format(
            report=_report(P, press, classes, ranked[:SHOW]), n=PER_ROUND)})
    for c in pool.values():
        c["score"] = round(c["acoustic"] + lm_weight * np.log(max(c["plausibility"], 1e-3)), 2)
    final = sorted(pool.values(), key=lambda c: -c["score"])
    cost = (tok_in * PRICE_IN + tok_out * PRICE_OUT) / 1e6
    return {"text": final[0]["text"], "candidates": final[:20], "rounds": history,
            "model": model_used, "context_used": bool(context), "effort": effort,
            "input_tokens": tok_in, "output_tokens": tok_out, "cost_usd": round(cost, 4),
            "request_id": request_ids[-1], "method": "refine"}
