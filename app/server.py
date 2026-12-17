"""Local recorder for the keyboard audio experiment.

Serves the recording page and stores sessions under ../sessions/. Binds to
127.0.0.1 only. Run with the project venv:  .venv/bin/python app/server.py
"""
from datetime import datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import json
import re
import struct
import sys

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
SESSIONS = ROOT / "sessions"
SR = 48000
sys.path.insert(0, str(ROOT))
from score import distance, words  # noqa: E402  (same metrics as the archived scores)


READ_EVIDENCE = "rich"    # what the language model sees by default; see decoder/compare_backends.py


def load_envrc():
    """Pick up `export NAME=value` lines from the repo's .envrc (gitignored) so keys set
    up for direnv also reach this server, however it was started. Never overrides."""
    import os
    path = ROOT / ".envrc"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        m = re.match(r"\s*export\s+([A-Z_][A-Z0-9_]*)=(.*)$", line)
        if m and m.group(1) not in os.environ:
            os.environ[m.group(1)] = m.group(2).strip().strip("'\"")


load_envrc()

ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-(training|blind)$")


def wav_header(n_samples, sr=SR):
    data = n_samples * 4
    return (b"RIFF" + struct.pack("<I", 36 + data) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHH", 16, 3, 1, sr, sr * 4, 4, 32)
            + b"data" + struct.pack("<I", data))


def session_dir(sid):
    if not ID_RE.match(sid or ""):
        raise ValueError("bad session id")
    return SESSIONS / sid


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def score_state(d):
    g, o = read_json(d / "guess.json"), read_json(d / "original.json")
    return {"guess": g and g["text"], "guess_locked_at": g and g["locked_at"],
            "original": o and o["text"], "score": read_json(d / "score.json"),
            "decode": read_json(d / "decode.json"), "read": read_json(d / "read.json")}


def compute_score(ref, pred):
    ce, we = distance(ref, pred), distance(words(ref), words(pred))
    return {"char_edits": ce, "char_len": len(ref), "char_similarity": round(1 - ce / len(ref), 4),
            "word_edits": we, "word_len": len(words(ref)),
            "word_similarity": round(1 - we / max(1, len(words(ref))), 4)}


def fresh_check(d):
    """Capture check for a session, recomputed if it was made by an older method."""
    from check_capture import check_session, VERSION
    check = read_json(d / "check.json")
    if (d / "audio.f32").exists() and (not check or check.get("version") != VERSION):
        check = check_session(d)
        (d / "check.json").write_text(json.dumps(check, indent=1))
    return check


def summary(d):
    meta = json.loads((d / "meta.json").read_text())
    return {"id": d.name, "mode": meta.get("mode"), "seconds": meta.get("seconds"),
            "keys": sum(k.get("type") == "down" for k in meta.get("keys", [])), "check": fresh_check(d),
            "guess_locked": (d / "guess.json").exists(), "decoded": (d / "decode.json").exists(), "score": read_json(d / "score.json")}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002 - matches base signature
        sys.stderr.write("%s %s\n" % (self.command, self.path))

    def send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self.send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/sessions":
            SESSIONS.mkdir(exist_ok=True)
            items = [summary(d) for d in sorted(SESSIONS.iterdir(), reverse=True) if (d / "meta.json").exists()]
            return self.send(200, items)
        m = re.match(r"^/api/sessions/([^/]+)/score$", self.path)
        if m:
            try:
                d = session_dir(m.group(1))
            except ValueError as exc:
                return self.send(400, {"error": str(exc)})
            return self.send(200, score_state(d))
        self.send(404, {"error": "not found"})

    def do_POST(self):
        try:
            if self.path == "/api/sessions":
                return self.create()
            m = re.match(r"^/api/sessions/([^/]+)/(audio|check|guess|reveal|decode|read)$", self.path)
            if m and m.group(2) == "read":
                return self.read(session_dir(m.group(1)))
            if m and m.group(2) == "decode":
                return self.decode(session_dir(m.group(1)))
            if m and m.group(2) in ("guess", "reveal"):
                return self.blind_text(session_dir(m.group(1)), m.group(2))
            if m and m.group(2) == "audio":
                return self.audio(session_dir(m.group(1)))
            if m and m.group(2) == "check":
                return self.check(session_dir(m.group(1)))
        except ValueError as exc:
            return self.send(400, {"error": str(exc)})
        self.send(404, {"error": "not found"})

    def create(self):
        meta = json.loads(self.body())
        mode = meta.get("mode")
        if mode not in ("training", "blind"):
            raise ValueError("mode must be training or blind")
        if mode == "blind":
            meta.pop("keys", None)
            meta.pop("typed", None)
        sid = datetime.now().strftime("%Y%m%d-%H%M%S-") + mode
        d = SESSIONS / sid
        d.mkdir(parents=True, exist_ok=False)
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        self.send(201, {"id": sid})

    def audio(self, d):
        if not d.exists() or (d / "audio.f32").exists():
            raise ValueError("unknown session or audio already uploaded")
        raw = self.body()
        if len(raw) % 4:
            raise ValueError("audio must be float32")
        (d / "audio.f32").write_bytes(raw)
        (d / "audio.wav").write_bytes(wav_header(len(raw) // 4) + raw)
        self.send(200, {"bytes": len(raw), "seconds": round(len(raw) / 4 / SR, 2)})

    def blind_text(self, d, step):
        """Guess must be locked before the original is accepted; neither can be overwritten."""
        meta = read_json(d / "meta.json")
        if not meta or meta.get("mode") != "blind":
            raise ValueError("scoring is only for blind sessions")
        text = self.body().decode("utf-8").strip()
        if not text:
            raise ValueError("empty text")
        stamp = datetime.now().isoformat(timespec="seconds")
        if step == "guess":
            if (d / "guess.json").exists():
                raise ValueError("guess already locked")
            (d / "guess.json").write_text(json.dumps({"text": text, "locked_at": stamp}, indent=1))
        else:
            guess = read_json(d / "guess.json")
            if not guess:
                raise ValueError("lock the model's guess before revealing the original")
            if (d / "original.json").exists():
                raise ValueError("original already revealed")
            (d / "original.json").write_text(json.dumps({"text": text, "revealed_at": stamp}, indent=1))
            (d / "score.json").write_text(json.dumps(compute_score(text, guess["text"]), indent=1))
        self.send(200, score_state(d))

    def decode(self, d):
        meta = read_json(d / "meta.json")
        if not meta or meta.get("mode") != "blind" or not (d / "audio.f32").exists():
            raise ValueError("decode needs a saved blind session")
        if (d / "original.json").exists():
            raise ValueError("original already revealed; decoding now wouldn't be blind")
        from decoder.service import decode_session
        result = decode_session(d, SESSIONS)
        (d / "decode.json").write_text(json.dumps(result, indent=1))
        self.send(200, result)

    def read(self, d):
        """A language model reads the decoder's evidence.
        Body: {"context": "...", "backend": "gpt" | "claude"}; context empty for none."""
        decoded = read_json(d / "decode.json")
        if not decoded:
            raise ValueError("run the decoder first")
        if (d / "original.json").exists():
            raise ValueError("original already revealed; reading now wouldn't be blind")
        body = self.body()
        args = json.loads(body) if body else {}
        context = (args.get("context") or "").strip()
        backend = "claude" if args.get("backend") == "claude" else "gpt"
        evidence = args.get("evidence") if args.get("evidence") in ("basic", "rich") else READ_EVIDENCE
        import anthropic
        import openai
        from decoder.reader import read
        try:
            result = read(decoded, context or None, backend=backend, evidence=evidence)
            result["evidence"] = evidence
        except openai.AuthenticationError:
            return self.send(401, {"error": "OpenAI key missing or invalid: put `export OPENAI_API_KEY=...` in .envrc and restart the server"})
        except openai.OpenAIError as exc:
            return self.send(502, {"error": f"OpenAI API error: {exc}"})
        except (anthropic.AuthenticationError, anthropic.WorkloadIdentityError):
            # WorkloadIdentityError: the saved `ant auth login` refresh token has expired
            return self.send(401, {"error": "Claude API sign-in missing or expired: run `ant auth login` (or set ANTHROPIC_API_KEY)"})
        except (anthropic.AnthropicError, RuntimeError) as exc:
            return self.send(502, {"error": f"Claude API error: {exc}"})
        if context:
            result["context"] = context
        (d / "read.json").write_text(json.dumps(result, indent=1))
        self.send(200, result)

    def check(self, d):
        from check_capture import check_session  # numpy/scipy only needed here
        result = check_session(d)
        (d / "check.json").write_text(json.dumps(result, indent=1))
        self.send(200, result)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"Recorder on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
