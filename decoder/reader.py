"""Optional reading step: Claude reads the decoder's evidence and writes the sentence.

This is the step that took the archived run from 58% to 96%: a model reasons over
noisy keys, word options and English context. Here it is repeatable and logged.

Personal context (facts about the typist) is OFF unless passed explicitly, so
benchmark scores don't silently depend on knowing who typed.

Credentials: `ant auth login` (or ANTHROPIC_API_KEY). Each call sends only the
decoder's evidence (letters and word options), never audio.
"""
import re

import anthropic
import numpy as np

MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4.00, 20.00            # $ per million tokens, claude-opus-5-5

SYSTEM = """You reconstruct typed text from a noisy acoustic keystroke decoder.

A microphone recorded someone typing. A classifier guessed which key made each sound. The
evidence has known failure modes:
- Spaces are reliable, so word boundaries are usually right.
- Letters are often wrong but the correct key is usually in the top 3 for that press.
- Some presses are spurious (key releases, typo corrections), and some keys were missed.
- ⇧ marks Shift (next letter capitalised). Apostrophes cannot be detected, so contractions
  like "I'm" or "can't" show up as "im" / "cant" or similar.
- The dictionary options are only single-word guesses; the right word may be absent,
  especially for names, slang, or unusual words.

Use sentence-level context to pick the most plausible text that fits the evidence. Stay close
to the evidence: don't invent content the presses can't support, and keep the same number of
words unless the evidence clearly shows a merge or split. Punctuate and capitalise naturally.

Reply with the reconstruction only, inside <text></text> tags."""


def _evidence(decoded):
    lines = []
    for n, w in enumerate(decoded["words"], 1):
        scores = np.array([o["score"] for o in w["options"]])
        rel = np.exp(scores - scores.max()); rel /= rel.sum()
        opts = ", ".join(f"{o['word']} {r:.0%}" for o, r in zip(w["options"], rel))
        lines.append(f"{n}. keys: {' '.join(w['keys'])} | options: {opts}")
    return "\n".join(lines)


def build_prompt(decoded, context=None):
    msg = ("Each line is one word. 'keys' lists the top-3 candidate keys for each press, best "
           "first. 'options' are dictionary words with relative likelihoods.\n\n"
           f"Raw decoder output:\n{decoded['raw']}\n\nPer-word evidence:\n{_evidence(decoded)}")
    if context:
        msg += f"\n\nContext about the typist (may or may not be relevant): {context}"
    return msg


def read(decoded, context=None, effort="high", client=None):
    client = client or anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        thinking={"type": "adaptive"},
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                 # rerun on a fallback model if this one declines
        messages=[{"role": "user", "content": build_prompt(decoded, context)}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("the model declined this request")
    out = "".join(b.text for b in response.content if b.type == "text")
    m = re.search(r"<text>(.*?)</text>", out, re.S)
    u = response.usage
    cost = (u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT) / 1e6
    return {"text": (m.group(1) if m else out).strip(), "model": response.model,
            "context_used": bool(context), "effort": effort,
            "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "cost_usd": round(cost, 4), "request_id": response._request_id}
