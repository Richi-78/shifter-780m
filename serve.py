#!/usr/bin/env python3
"""OpenAI-compatible server for the shifter-780m engine.

  .venv/bin/python serve.py --model models/Qwen3.6-35B-A3B-SQ4.gguf [--port 8000]
                            [--capacity 32768] [--host 127.0.0.1]

Endpoints: GET /v1/models, POST /v1/chat/completions (stream or not),
POST /v1/completions (raw prompt). The tokenizer and chat template are the
ones embedded in the checkpoint. One request runs at a time; the engine keeps
the last prompt's state, so a follow-up turn only prefills its new tokens.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
import sqref  # noqa: E402  (GGUF + embedded resources)

HERE = os.path.dirname(os.path.abspath(__file__))
EOS = (248046, 248044)  # <|im_end|>, <|endoftext|>


class Engine:
    """The C++ worker process and the token sequence its state holds."""

    def __init__(self, model, capacity, engine):
        self.p = subprocess.Popen([engine, "--model", model, "--serve", "--capacity", str(capacity)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        hello = self.read()
        if not hello.get("ready"):
            raise RuntimeError(f"engine failed to start: {hello}")
        self.capacity = hello["capacity"]
        self.tokens = []      # sequence the engine state has consumed
        self.snap = None      # sequence at snapshot slot 0
        self.lock = threading.Lock()

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited")
        msg = json.loads(line)
        if "error" in msg:
            raise RuntimeError(msg["error"])
        return msg

    def call(self, **req):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        return self.read()

    def prepare(self, prompt, split=None):
        """Bring the engine to the state after `prompt`; return tokens prefilled.

        `split` is where the conversation ends and the generation prefix
        (assistant header, empty think block) begins: the snapshot is taken
        there, because the next turn re-renders history without that prefix."""
        if len(prompt) >= self.capacity:
            raise ValueError(f"prompt of {len(prompt)} tokens exceeds capacity {self.capacity}")
        if split is None or not 0 < split <= len(prompt):
            split = len(prompt)
        if self.tokens and len(prompt) > len(self.tokens) and prompt[:len(self.tokens)] == self.tokens:
            done = len(self.tokens)
        elif self.snap is not None and len(prompt) > len(self.snap) and prompt[:len(self.snap)] == self.snap:
            self.call(op="restore", slot=0)
            done = len(self.snap)
        else:
            self.call(op="reset")
            done = 0
        fed = 0
        if done < split:
            self.call(op="feed", ids=prompt[done:split])
            fed += split - done
            done = split
            self.call(op="snapshot", slot=0)
            self.snap = list(prompt[:split])
        if done < len(prompt):
            self.call(op="feed", ids=prompt[done:])
            fed += len(prompt) - done
        self.tokens = list(prompt)
        return fed

    def generate(self, max_tokens, sampling):
        """Yield generated token ids. A stop token is yielded last, not consumed;
        the caller may stop iterating at any point."""
        self.call(op="begin", stop=list(EOS), **sampling)
        for _ in range(max_tokens):
            msg = self.call(op="next")
            if msg["consumed"]:
                self.tokens.append(msg["tok"])
            yield msg["tok"]
            if not msg["consumed"]:
                return


TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_tool_calls(text):
    calls = []
    for m in TOOL_RE.finditer(text):
        args = {}
        for p in PARAM_RE.finditer(m.group(2)):
            v = p.group(2)
            try:
                args[p.group(1)] = json.loads(v)
            except ValueError:
                args[p.group(1)] = v
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": m.group(1).strip(), "arguments": json.dumps(args, ensure_ascii=False)}})
    content = TOOL_RE.sub("", text).strip() if calls else text
    return content, calls


def normalize_messages(messages):
    """Parse JSON-string tool_call arguments into dicts for the Qwen Jinja template."""
    out = []
    for msg in messages:
        if msg.get("tool_calls"):
            m = dict(msg)
            tcs = []
            for tc in msg["tool_calls"]:
                tc = dict(tc)
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn = dict(fn)
                    try:
                        parsed = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except ValueError:
                        fn["arguments"] = {"raw": fn["arguments"]}
                    tc["function"] = fn
                elif isinstance(tc.get("arguments"), str):
                    try:
                        parsed = json.loads(tc["arguments"]) if tc["arguments"].strip() else {}
                        tc["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except ValueError:
                        tc["arguments"] = {"raw": tc["arguments"]}
                tcs.append(tc)
            m["tool_calls"] = tcs
            out.append(m)
        else:
            out.append(msg)
    return out


class Model:
    def __init__(self, args):
        g = sqref.Gguf(args.model)
        self.tok = sqref.tokenizer(g)
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(msg):
            raise ValueError(msg)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = lambda v, indent=None: json.dumps(v, ensure_ascii=False, indent=indent)
        self.template = env.from_string(bytes(g.raw("resources.text.chat_template.jinja")).decode())
        self.name = args.name
        self.engine = Engine(args.model, args.capacity, args.engine)
        del g

    def render(self, body):
        kwargs = dict(body.get("chat_template_kwargs") or {})
        return self.template.render(messages=normalize_messages(body["messages"]), tools=body.get("tools"),
                                    add_generation_prompt=True, **kwargs)

    def sampling(self, body):
        t = body.get("temperature")
        s = {"temperature": 0.6 if t is None else float(t),
             "top_p": float(body.get("top_p", 0.95)), "top_k": int(body.get("top_k", 20)),
             "min_p": float(body.get("min_p", 0.0)),
             "presence_penalty": float(body.get("presence_penalty", 0.0))}
        if body.get("seed") is not None:
            s["seed"] = int(body["seed"])
        return s

    def split_point(self, body, ids):
        """Token count of the conversation without the generation prefix."""
        try:
            kwargs = dict(body.get("chat_template_kwargs") or {})
            base = self.template.render(messages=normalize_messages(body["messages"]), tools=body.get("tools"),
                                        add_generation_prompt=False, **kwargs)
        except Exception:
            return None
        b = self.tok.encode(base, add_special_tokens=False).ids
        return len(b) if ids[:len(b)] == b else None

    def run(self, prompt_ids, body, split=None):
        """Yield (delta_text, finish) pieces; holds the engine lock throughout."""
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        e = self.engine
        with e.lock:
            t0 = time.time()
            fed = e.prepare(prompt_ids, split)
            t1 = time.time()
            out, text, finish = [], "", "length"
            # Incremental detokenization over a short window (prefix/read offsets).
            pre, rd = 0, 0
            for tok in e.generate(min(max_tokens, e.capacity - len(prompt_ids) - 1), self.sampling(body)):
                if tok in EOS:
                    finish = "stop"
                    break
                out.append(tok)
                prev = self.tok.decode(out[pre:rd])
                cur = self.tok.decode(out[pre:])
                if len(cur) <= len(prev) or cur.endswith("\ufffd"):
                    continue
                delta = cur[len(prev):]
                pre, rd = rd, len(out)
                full = text + delta
                cut = min((full.find(s, max(0, len(text) - len(s))) for s in stops if s in full), default=-1)
                if cut >= 0:
                    yield full[len(text):cut], None
                    finish = "stop"
                    break
                yield delta, None
                text = full
            self.stats = {"prompt_tokens": len(prompt_ids), "prefilled": fed,
                          "completion_tokens": len(out), "prefill_s": t1 - t0,
                          "decode_s": time.time() - t1}
            yield "", finish


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    model: Model = None

    def log_message(self, fmt, *a):
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % a))

    def send_json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            self.send_json(200, {"object": "list", "data": [
                {"id": self.model.name, "object": "model", "owned_by": "local"}]})
        elif self.path.rstrip("/") in ("/health", ""):
            self.send_json(200, {"status": "ok"})
        else:
            self.send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path.rstrip("/") == "/v1/chat/completions":
                self.chat(body)
            elif self.path.rstrip("/") == "/v1/completions":
                self.completion(body)
            else:
                self.send_json(404, {"error": {"message": "not found"}})
        except (ValueError, KeyError, TypeError) as e:
            self.send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        except Exception as e:  # engine failure
            self.send_json(500, {"error": {"message": str(e), "type": "server_error"}})

    def sse(self, obj):
        data = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode()
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def start_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def end_stream(self):
        self.wfile.write(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
        self.wfile.flush()

    def chat(self, body):
        m = self.model
        prompt = m.render(body)
        thinking = prompt.endswith("<think>\n")
        ids = m.tok.encode(prompt, add_special_tokens=False).ids
        cid, created = "chatcmpl-" + uuid.uuid4().hex, int(time.time())
        base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": m.name}
        stream = bool(body.get("stream"))
        if stream:
            self.start_stream()
            self.sse(dict(base, choices=[{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]))
        text, in_think, held, finish = "", thinking, "", None
        for delta, fin in m.run(ids, body, m.split_point(body, ids)):
            text += delta
            if fin:
                finish = fin
            if not stream or not delta:
                continue
            held += delta
            if in_think:
                if "</think>" in held:
                    r, held = held.split("</think>", 1)
                    if r:
                        self.sse(dict(base, choices=[{"index": 0, "delta": {"reasoning_content": r}, "finish_reason": None}]))
                    in_think, held = False, held.lstrip("\n")
                elif not "</think>".startswith(held[-8:].lstrip()) or len(held) > 16:
                    keep = 8
                    r, held = held[:-keep], held[-keep:]
                    if r:
                        self.sse(dict(base, choices=[{"index": 0, "delta": {"reasoning_content": r}, "finish_reason": None}]))
            if not in_think and held:
                if not text.split("</think>")[-1].strip():
                    held = ""  # leading newlines after </think>
                    continue
                if "<tool_call>" in text.split("</think>")[-1]:
                    continue  # tool calls are sent whole at the end
                safe = held if "<" not in held[-12:] else held[:held.rfind("<")]
                if safe:
                    self.sse(dict(base, choices=[{"index": 0, "delta": {"content": safe}, "finish_reason": None}]))
                    held = held[len(safe):]
        reasoning, content = "", text
        if thinking:
            if "</think>" in text:
                reasoning, content = text.split("</think>", 1)
            else:
                reasoning, content = text, ""
        content, calls = parse_tool_calls(content.strip("\n"))
        if calls:
            finish = "tool_calls"
        usage = {"prompt_tokens": m.stats["prompt_tokens"], "completion_tokens": m.stats["completion_tokens"],
                 "total_tokens": m.stats["prompt_tokens"] + m.stats["completion_tokens"]}
        sys.stderr.write("chat: %(prompt_tokens)d prompt (%(prefilled)d prefilled, %(prefill_s).2f s), "
                         "%(completion_tokens)d out (%(decode_s).2f s)\n" % m.stats)
        if stream:
            if held and not in_think and not calls:
                self.sse(dict(base, choices=[{"index": 0, "delta": {"content": held}, "finish_reason": None}]))
            elif in_think and held:
                self.sse(dict(base, choices=[{"index": 0, "delta": {"reasoning_content": held}, "finish_reason": None}]))
            if calls:
                if content:
                    self.sse(dict(base, choices=[{"index": 0, "delta": {"content": content}, "finish_reason": None}]))
                self.sse(dict(base, choices=[{"index": 0, "delta": {"tool_calls": [
                    dict(c, index=i) for i, c in enumerate(calls)]}, "finish_reason": None}]))
            self.sse(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}], usage=usage))
            self.end_stream()
            return
        msg = {"role": "assistant", "content": content}
        if reasoning:
            msg["reasoning_content"] = reasoning.strip("\n")
        if calls:
            msg["tool_calls"] = calls
        self.send_json(200, {"id": cid, "object": "chat.completion", "created": created, "model": m.name,
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})

    def completion(self, body):
        m = self.model
        prompt = body["prompt"]
        ids = m.tok.encode(prompt, add_special_tokens=False).ids
        text, finish = "", None
        for delta, fin in m.run(ids, body):
            text += delta
            finish = fin or finish
        self.send_json(200, {"id": "cmpl-" + uuid.uuid4().hex, "object": "text_completion",
                             "created": int(time.time()), "model": m.name,
                             "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                             "usage": {"prompt_tokens": len(ids), "completion_tokens": m.stats["completion_tokens"]}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "models/Qwen3.6-35B-A3B-SQ4.gguf"))
    ap.add_argument("--engine", default=os.path.join(HERE, "build/engine"))
    ap.add_argument("--name", default="qwen3.6-35b-a3b-sq4")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--capacity", type=int, default=32768)
    args = ap.parse_args()
    Handler.model = Model(args)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    sys.stderr.write(f"serving {args.name} on http://{args.host}:{args.port}/v1\n")
    srv.serve_forever()


if __name__ == "__main__":
    main()
