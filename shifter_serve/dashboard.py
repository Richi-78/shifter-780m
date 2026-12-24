"""Built-in stats dashboard: per-request telemetry plus a self-contained HTML page.

Records metadata only (token counts, timings, cache hit kind) - never
prompt or response text. GET / serves the page, GET /stats the JSON snapshot.
"""
import json
import os
import threading
import time
from collections import deque
from pathlib import Path

from shifter_serve.ui import page


def dashboard_html():
    return page('dashboard')


GPU_BUSY_PATHS = sorted(
    "/sys/class/drm/card%d/device/gpu_busy_percent" % i
    for i in range(16)
    if os.path.exists("/sys/class/drm/card%d/device/gpu_busy_percent" % i))


def gpu_busy_percent():
    """First readable AMD GPU busy %% (0-100), or None."""
    for path in GPU_BUSY_PATHS:
        try:
            with open(path) as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            continue
    return None


# Resolve sensor paths once; never read hardware from the generation loop.
HWMON = next((p for path in GPU_BUSY_PATHS[:1]
              for p in Path(path).parent.glob('hwmon/hwmon*')), None)


def sensor(name, scale):
    if HWMON:
        try:
            return round(int((HWMON / name).read_text()) / scale, 1)
        except (OSError, ValueError):
            pass
    return None


class Stats:
    """Per-request telemetry: in-memory ring buffer + optional JSONL history.

    Records metadata only (token counts, timings, cache hit kind) - never
    prompt or response text.
    """

    def __init__(self, name, capacity, log_path="", keep=500):
        self.lock = threading.Lock()
        self.name, self.capacity = name, capacity
        self.log_path = log_path
        self.started = time.time()
        self.requests = deque(maxlen=keep)
        self.n = 0
        self.tot = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
                    "prefilled": 0, "prefill_s": 0.0, "decode_s": 0.0,
                    "spec_rounds": 0, "spec_accepted": 0, "spec_drafted": 0}
        self.cache_hits = {}   # live/active/pinned/disk/miss -> count
        self.finishes = {}     # stop/length/tool_calls -> count
        self.busy = 0          # in-flight requests (dashboard "generating" state)
        self.live = {"active": False, "out_tokens": 0, "decode_start": 0.0,
                     "prefill_s": 0.0, "prefill_tokens": 0, "t0": 0.0,
                     "prefill_done": 0, "prefill_total": 0, "prefill_elapsed": 0.0}

    def begin(self):
        with self.lock:
            self.busy += 1

    def end(self):
        with self.lock:
            self.busy = max(0, self.busy - 1)

    def live_start(self):
        with self.lock:
            self.live.update(active=True, out_tokens=0, decode_start=0.0,
                             prefill_s=0.0, prefill_tokens=0, t0=time.time(),
                             prefill_done=0, prefill_total=0, prefill_elapsed=0.0)

    def live_prefill_progress(self, done, total, elapsed_s):
        """Mid-prefill progress (same ticks the terminal progress lines use), so the
        dashboard can show prefill speed and percent while the prompt is still feeding."""
        with self.lock:
            self.live["prefill_done"] = done
            self.live["prefill_total"] = total
            self.live["prefill_elapsed"] = elapsed_s

    def live_prefill_done(self, prefill_s, tokens=0):
        with self.lock:
            self.live["prefill_s"] = prefill_s
            self.live["prefill_tokens"] = tokens

    def live_decode_start(self, when):
        with self.lock:
            self.live["decode_start"] = when

    def live_token(self):
        with self.lock:
            self.live["out_tokens"] += 1

    def live_end(self):
        with self.lock:
            self.live["active"] = False

    def record(self, stats, finish, ephemeral=False):
        s = stats
        cached = max(0, s["prompt_tokens"] - s["prefilled"])
        rounds, accepted, drafted = s.get("spec") or (
            s.get("spec_rounds", 0), s.get("spec_accepted", 0), s.get("spec_drafted", 0))
        rec = {"t": round(time.time(), 3), "n": self.n + 1, "finish": finish,
               "ephemeral": bool(ephemeral), "ttft_s": s.get("ttft_s"),
               "prompt_tokens": s["prompt_tokens"], "completion_tokens": s["completion_tokens"],
               "cached_tokens": cached, "prefilled": s["prefilled"],
               "prefill_s": round(s["prefill_s"], 3), "decode_s": round(s["decode_s"], 3),
               "prefill_tok_s": round(s["prefilled"] / s["prefill_s"], 1) if s["prefill_s"] > 0 else 0.0,
               "tok_s": round(s["tok_s"], 1),
               "spec_rounds": rounds, "spec_accepted": accepted, "spec_drafted": drafted,
               "cache": s.get("cache", "miss")}
        if self.log_path:
            try:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            except OSError:
                pass
        with self.lock:
            self.n += 1
            self.requests.append(rec)
            for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "prefilled",
                      "prefill_s", "decode_s"):
                self.tot[k] += s[k] if k in s else rec[k]
            self.tot["spec_rounds"] += rounds
            self.tot["spec_accepted"] += accepted
            self.tot["spec_drafted"] += drafted
            kind = rec["cache"]
            self.cache_hits[kind] = self.cache_hits.get(kind, 0) + 1
            self.finishes[finish] = self.finishes.get(finish, 0) + 1

    def snapshot(self):
        with self.lock:
            recent = list(self.requests)[-100:]
            tot = dict(self.tot)
            hits = dict(self.cache_hits)
            fin = dict(self.finishes)
            busy = bool(self.busy)
            live = dict(self.live)
            count = self.n
        tot["prefill_tok_s"] = round(tot["prefilled"] / tot["prefill_s"], 1) if tot["prefill_s"] > 0 else 0.0
        tot["tok_s"] = round(tot["completion_tokens"] / tot["decode_s"], 1) if tot["decode_s"] > 0 else 0.0
        tot["spec_accept"] = round(tot["spec_accepted"] / tot["spec_drafted"], 3) if tot["spec_drafted"] else 0.0
        if live["active"]:
            now = time.time()
            if live["decode_start"]:
                live["tok_s"] = round(live["out_tokens"] / max(1e-6, now - live["decode_start"]), 1)
            if live["prefill_s"] > 0 and live["prefill_tokens"]:
                live["prefill_tok_s"] = round(live["prefill_tokens"] / live["prefill_s"], 1)
            elif not live["decode_start"] and live["prefill_elapsed"] > 0 and live["prefill_done"] > 0:
                # still feeding: report the running prefill rate from progress ticks
                live["prefill_tok_s"] = round(live["prefill_done"] / live["prefill_elapsed"], 1)
            live["elapsed_s"] = round(now - live["t0"], 1)
        return {"model": self.name, "capacity": self.capacity,
                "uptime_s": round(time.time() - self.started, 1),
                "busy": busy, "live": live,
                "gpu_busy_percent": gpu_busy_percent(),
                "temperature_c": sensor('temp1_input', 1000),
                "power_w": sensor('power1_average', 1e6),
                "requests": count, "totals": tot, "cache_hits": hits, "finishes": fin,
                "recent": recent}
