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
- ⇧ marks Shift (next letter capitalised) and ⌫ marks Backspace (deletes the previous
  character, usually a typo the typist fixed). Keys never seen in training, often the
  apostrophe, can't be detected, so "I'm" or "can't" may show up as "im" / "cant".
- The dictionary options are only single-word guesses; the right word may be absent,
  especially for names, slang, or unusual words.

You also get quality numbers for this decode. Use them to judge how far to trust the letters:
when key confidence is high and there are no warnings, the top keys are usually right; when there
are warnings or confidence is low, the evidence is weak.

Use sentence-level context to pick the most plausible text that fits the evidence. Stay close
to the evidence: don't invent content the presses can't support, and keep the same number of
words unless the evidence clearly shows a merge or split. Where a word's evidence is too weak
to support any real word, prefer the most likely option from the evidence over a fluent
invention. Punctuate and capitalise naturally.

Reply with the reconstruction only, inside <text></text> tags."""


def _evidence(decoded):
    lines = []
    for n, w in enumerate(decoded["words"], 1):
        scores = np.array([o["score"] for o in w["options"]])
        rel = np.exp(scores - scores.max()); rel /= rel.sum()
        opts = ", ".join(f"{o['word']} {r:.0%}" for o, r in zip(w["options"], rel))
        lines.append(f"{n}. keys: {' '.join(w['keys'])} | options: {opts}")
    return "\n".join(lines)


def _quality(decoded):
    q = decoded.get("quality")
    if not q:
        return ""
    lines = [f"- Training: {q['training_keys']} labeled keys; {q['training_match_rate']:.0%} of logged training keys matched a sound",
             f"- Keypresses found: {q['presses_found']} (training suggests about {q['presses_expected']})",
             f"- Average confidence of the top key per press: {q['mean_key_confidence']:.0%}"]
    lines += [f"- WARNING: {w}" for w in q["warnings"]] or ["- No warnings"]
    return "Decode quality:\n" + "\n".join(lines) + "\n\n"


RICH = """Per-press timeline (one line per detected sound, in order). Columns: press number;
gap in ms since the previous press (typing rhythm: long gaps often come before a new word,
a capital or after a pause to think; very short gaps can be a double letter or a key roll);
loudness in dB (the spacebar, Shift and Enter usually sound different from letters);
detector confidence that this was a real keypress (low = maybe noise); then the top 4 keys
with probabilities.

The person switched to their editor before typing and back afterwards, so the start and
end may hold sounds that aren't text: mouse or trackpad clicks, Cmd-Tab, Enter or
Backspace in the editor. Presses marked [NOT TYPING] were cut off from the typing by a
pause and look like clicks; ignore them unless they clearly spell the start or end of the
text. Presses marked [EDGE?] are near the start or end and may or may not be typing.
The text usually starts at the first press with steady typing rhythm (gaps ~80-250 ms)."""


def _timeline(decoded):
    names = {"␣": "SPACE", "⇧": "SHIFT", "⌫": "BKSP"}
    lines = []
    for n, p in enumerate(decoded["press_detail"], 1):
        keys = " ".join(f"{names.get(k, k)} {v:.2f}" for k, v in p["keys"])
        gap = "-" if p["gap_ms"] is None else p["gap_ms"]
        flag = {"drop": "  [NOT TYPING]", "edge": "  [EDGE?]"}.get(p.get("flag", ""), "")
        lines.append(f"{n}. +{gap}ms {p['db']}dB conf {p['press']:.2f} | {keys}{flag}")
    return "\n".join(lines)


def build_prompt(decoded, context=None, evidence="basic"):
    if evidence == "rich" and decoded.get("press_detail"):
        msg = _quality(decoded) + RICH + "\n\n" + _timeline(decoded) + "\n\n" + (
            "Dictionary decoder's per-word reading (split at the most likely spaces):\n" + _evidence(decoded))
        if context:
            msg += f"\n\nContext about the typist (may or may not be relevant): {context}"
        return msg
    msg = _quality(decoded) + ("Each line is one word. 'keys' lists the top-3 candidate keys for each press, best "
           "first. 'options' are dictionary words with relative likelihoods.\n\n"
           f"Raw decoder output:\n{decoded['raw']}\n\nPer-word evidence:\n{_evidence(decoded)}")
    if context:
        msg += f"\n\nContext about the typist (may or may not be relevant): {context}"
    return msg


GPT_MODEL = "gpt-6.3-astra"
GPT_PRICE_IN, GPT_PRICE_OUT = 8.00, 40.00    # $ per million tokens, gpt-6.3-astra


def read_gpt(decoded, context=None, effort="high", evidence="basic"):
    """Same prompt and evidence as read(), sent to OpenAI's GPT-6.3 Astra instead.
    Credentials: OPENAI_API_KEY in the server's environment."""
    import openai
    client = openai.OpenAI()
    response = client.responses.create(
        model=GPT_MODEL,
        instructions=SYSTEM,
        input=build_prompt(decoded, context, evidence),
        reasoning={"effort": effort},
    )
    out = response.output_text or ""
    if not out.strip():
        raise RuntimeError(f"the model returned no text (status {response.status})")
    m = re.search(r"<text>(.*?)</text>", out, re.S)
    u = response.usage
    cost = (u.input_tokens * GPT_PRICE_IN + u.output_tokens * GPT_PRICE_OUT) / 1e6
    return {"text": (m.group(1) if m else out).strip(), "model": response.model,
            "context_used": bool(context), "effort": effort,
            "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "cost_usd": round(cost, 4), "request_id": response.id}


def read(decoded, context=None, effort="high", client=None, backend="claude", evidence="basic"):
    if backend == "gpt":
        return read_gpt(decoded, context, effort, evidence)
    client = client or anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        thinking={"type": "adaptive"},
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                 # rerun on a fallback model if this one declines
        messages=[{"role": "user", "content": build_prompt(decoded, context, evidence)}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("the model declined this request")
    out = "".join(b.text for b in response.content if b.type == "text")
    if not out.strip():
        # e.g. a fallback model spent its whole budget thinking (stop_reason max_tokens)
        raise RuntimeError(f"{response.model} returned no text (stop reason: {response.stop_reason})")
    m = re.search(r"<text>(.*?)</text>", out, re.S)
    u = response.usage
    cost = (u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT) / 1e6
    return {"text": (m.group(1) if m else out).strip(), "model": response.model,
            "context_used": bool(context), "effort": effort,
            "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "cost_usd": round(cost, 4), "request_id": response._request_id}


PROPOSE = """Now don't commit to one answer. Give {n} distinct candidate reconstructions that each
fit the evidence, best first. Vary them where the evidence is uncertain (different words
at doubtful positions, different readings of unclear stretches); keep them the same where
it is clear. Give each a probability that it is exactly what was typed (they need not sum
to 1). Each candidate will be checked against the audio by an acoustic model, so a less
fluent reading that matches the keys can still win.

Reply with lines of the form <candidate p="0.25">text</candidate> and nothing else."""


def propose(decoded, context=None, n=15, effort="high", client=None):
    """Ask Claude for n candidate sentences with plausibilities; the acoustic model picks."""
    client = client or anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM.replace("Reply with the reconstruction only, inside <text></text> tags.", ""),
        thinking={"type": "adaptive"},
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": build_prompt(decoded, context) + "\n\n" + PROPOSE.format(n=n)}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("the model declined this request")
    out = "".join(b.text for b in response.content if b.type == "text")
    cands = [(t.strip(), float(p)) for p, t in re.findall(r'<candidate p="([0-9.]+)">(.*?)</candidate>', out, re.S)]
    if not cands:
        raise RuntimeError("no candidates in the reply")
    u = response.usage
    cost = (u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT) / 1e6
    return {"candidates": cands, "model": response.model, "context_used": bool(context), "effort": effort,
            "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "cost_usd": round(cost, 4), "request_id": response._request_id}
