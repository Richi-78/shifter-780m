#!/usr/bin/env python3
"""Resume a large download over several HTTP range connections.

The bytes already in the output file stay untouched. Each connection writes its
own contiguous range to a chunk file next to it, so a failed run leaves an
exactly resumable plan instead of a file that only looks complete. On success
the chunks are appended to the output in order.

Only 206 responses are accepted: a server that ignored Range would otherwise be
recorded as if it had returned the requested bytes.
"""

import argparse
import json
import os
import shutil
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BLOCK = 1 << 20
CHUNK_MARGIN = 8  # do not split into pieces smaller than this many MiB


def download_range(url, path, start, end, progress, timeout):
    have = os.path.getsize(path) if os.path.exists(path) else 0
    offset = start + have
    attempts = 0
    with open(path, "r+b" if os.path.exists(path) else "w+b") as stream:
        stream.seek(offset - start)
        while offset <= end:
            if attempts >= 5:
                progress.fail(f"{os.path.basename(path)} stopped at {offset}")
                return
            attempts += 1
            request = Request(url, headers={"Range": f"bytes={offset}-{end}"})
            try:
                with urlopen(request, timeout=timeout) as response:
                    if response.status != 206:
                        raise RuntimeError(f"server answered {response.status}, not 206")
                    header = response.headers.get("Content-Range", "")
                    if not header.startswith(f"bytes {offset}-{end}/"):
                        raise RuntimeError(f"unexpected Content-Range: {header!r}")
                    while offset <= end:
                        block = response.read(min(BLOCK, end - offset + 1))
                        if not block:
                            raise RuntimeError("connection closed early")
                        stream.write(block)
                        stream.flush()
                        offset += len(block)
                        progress.add(len(block))
            except (HTTPError, URLError, RuntimeError, TimeoutError, OSError) as error:
                if offset > end:
                    return
                progress.fail(f"{os.path.basename(path)}: {error}; retrying")
                time.sleep(min(2.0 * attempts, 5.0))


class Progress:
    def __init__(self):
        self.lock = threading.Lock()
        self.done = 0
        self.errors = []

    def add(self, count):
        with self.lock:
            self.done += count

    def fail(self, message):
        with self.lock:
            self.errors.append(message)


def load_plan(path, size):
    if os.path.exists(path):
        with open(path) as stream:
            plan = json.load(stream)
        if plan.get("size") != size:
            raise SystemExit("plan file does not match the expected size; remove it to restart")
        return plan
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", required=True, type=int, help="exact final byte count")
    parser.add_argument("--connections", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    if not 1 <= args.connections <= 16:
        raise SystemExit("--connections must be 1..16")

    base = os.path.getsize(args.out) if os.path.exists(args.out) else 0
    if base > args.size:
        raise SystemExit(f"{args.out} is larger than the expected {args.size} bytes")
    if base == args.size:
        print(f"{args.out} already complete")
        return

    chunks_dir = args.out + ".chunks"
    plan_path = args.out + ".plan.json"
    plan = load_plan(plan_path, args.size)
    if plan is None:
        remaining = args.size - base
        count = max(1, min(args.connections, remaining // (CHUNK_MARGIN * BLOCK)))
        span = remaining // count
        ranges = []
        for i in range(count):
            start = base + i * span
            end = args.size - 1 if i == count - 1 else base + (i + 1) * span - 1
            ranges.append([start, end])
        plan = {"size": args.size, "base": base, "ranges": ranges}
        os.makedirs(chunks_dir, exist_ok=True)
        with open(plan_path, "w") as stream:
            json.dump(plan, stream)
    os.makedirs(chunks_dir, exist_ok=True)

    paths = [os.path.join(chunks_dir, f"chunk{k:02d}") for k in range(len(plan["ranges"]))]
    progress = Progress()
    pending = []
    for path, (start, end) in zip(paths, plan["ranges"]):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have > end - start + 1:
            raise SystemExit(f"{path} is longer than its range; remove it to restart")
        progress.add(have)
        if have <= end - start:
            pending.append((path, start, end))

    print(f"resuming at {base} of {args.size} bytes with {len(pending)} active range(s)")
    threads = [
        threading.Thread(target=download_range,
                         args=(args.url, path, start, end, progress, args.timeout),
                         daemon=True)
        for path, start, end in pending
    ]
    started = time.monotonic()
    for thread in threads:
        thread.start()
    last_done, last_time = progress.done, started
    while any(thread.is_alive() for thread in threads):
        time.sleep(5)
        with progress.lock:
            done = progress.done
            errors = list(progress.errors)
            progress.errors.clear()
        now = time.monotonic()
        window = (done - last_done) / max(now - last_time, 1e-9)
        last_done, last_time = done, now
        left = args.size - base - done
        eta = left / window if window > 0 else float("inf")
        print(f"  {100 * (base + done) / args.size:5.1f}%  {window / 1e6:5.1f} MB/s  "
              f"ETA {eta / 60:4.1f} min", flush=True)
        for message in errors:
            print(f"  note: {message}", flush=True)
    for thread in threads:
        thread.join()

    if progress.done != args.size - base:
        raise SystemExit(f"incomplete: {base + progress.done} of {args.size} bytes; rerun to resume")
    with open(args.out, "ab") as out:
        for path in paths:
            with open(path, "rb") as chunk:
                shutil.copyfileobj(chunk, out, BLOCK)
    if os.path.getsize(args.out) != args.size:
        raise SystemExit("assembled file has the wrong size")
    shutil.rmtree(chunks_dir)
    os.unlink(plan_path)
    elapsed = time.monotonic() - started
    print(f"complete: {args.size} bytes ({progress.done / 1e6 / max(elapsed, 1e-9):.1f} MB/s "
          f"over {elapsed:.0f} s)")


if __name__ == "__main__":
    main()
