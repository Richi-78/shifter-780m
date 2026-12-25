"""Text serving checks, plus opt-in native streaming tests on a real single-file GGUF."""

import math
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from shifter_serve.generation import Model
from shifter_serve.output import NemoParser


class TestNemoChat(unittest.TestCase):
    def test_control_tokens_split_across_chunks(self):
        parser = NemoParser()
        text = '[THINK]r[/THINK]a[TOOL_CALLS]lookup[ARGS]{"q":"abc"}[TOOL_CALLS]done[ARGS]{}'
        events = []
        for char in text:
            events += parser.feed(char)
        events += parser.finalize()
        self.assertEqual(events, [("reasoning", "r"), ("content", "a")])
        self.assertEqual((parser.reasoning, parser.content), ("r", "a"))
        self.assertEqual([x["function"] for x in parser.calls], [
            {"name": "lookup", "arguments": '{"q":"abc"}'}, {"name": "done", "arguments": "{}"}])

    def test_plain_answer_and_unclosed_marker(self):
        p = NemoParser()
        p.feed("Answer [1] [TH")
        p.finalize()
        self.assertEqual(p.content, "Answer [1] [TH")
        self.assertEqual(p.reasoning, "")

    def test_effort(self):
        m = Model.__new__(Model)
        m.is_nemochonk, m.default_thinking = True, None
        self.assertEqual(m.template_kwargs({}), {"reasoning_effort": "high"})
        self.assertEqual(m.template_kwargs({"reasoning": {"effort": "max"}}), {"reasoning_effort": "max"})
        self.assertEqual(m.template_kwargs({}, ephemeral=True), {"reasoning_effort": "low"})
        with self.assertRaisesRegex(ValueError, "low, high or max"):
            m.template_kwargs({"reasoning_effort": "off"})


@unittest.skipUnless(os.environ.get("NEMO_GGUF"), "set NEMO_GGUF to run real Vulkan and NVMe tests")
class TestNemoStreaming(unittest.TestCase):
    def engine(self, *args, budget=1, ids="1,3,1558,4,34"):
        root = Path(__file__).resolve().parents[1]
        model = Path(os.environ["NEMO_GGUF"]).expanduser().resolve()
        return subprocess.run([root / "build/engine", "--model", model,
                               "--capacity", "8192", "--expert-cache-gib", str(budget), "--ids", ids, *args],
                              check=True, capture_output=True, text=True, timeout=180)

    def test_microbatch_tail_and_decode(self):
        # Two full tiles plus a tail; each batch must leave the same recurrent and KV state.
        ids = "1,3,1558,4,34,1073,1558,4,34,1073,1558"
        with tempfile.TemporaryDirectory() as d:
            serial, batched = Path(d) / "serial.bin", Path(d) / "batched.bin"
            for chunk, path in [(1, serial), (4, batched)]:
                result = self.engine("--io-backend", os.getenv("NEMO_IO", "auto"), "--prefill",
                                     "--chunk", str(chunk), "--gen", "3", "--logits", path, budget=4, ids=ids)
                self.assertIn(f"prefill microbatch {chunk}", result.stderr)
            self.assertEqual(serial.stat().st_size, 3 * 262144 * 4)
            self.assertTrue(serial.read_bytes() == batched.read_bytes(), "batching changed logits")

    def test_backends_and_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            baseline, streamed = Path(d) / "pread.bin", Path(d) / "stream.bin"
            # Five top-10 selections fit without eviction at 4 GiB on IQ3_XXS.
            self.engine("--io-backend", "pread", "--logits", baseline, budget=4)
            result = self.engine("--io-backend", os.getenv("NEMO_IO", "auto"), "--prefill", "--logits", streamed)
            self.assertIn("misses", result.stderr)
            self.assertIn("prefill microbatch 1", result.stderr)
            data = streamed.read_bytes()
            self.assertEqual(len(data), 262144 * 4)
            self.assertTrue(all(math.isfinite(v) for v, in struct.iter_unpack("<f", data)))
            self.assertTrue(any(data))
            self.assertTrue(data == baseline.read_bytes(), "streaming changed logits")
            self.assertIn("KL(prefill||decode)=0.000e+00", self.engine("--check-decode").stdout)
