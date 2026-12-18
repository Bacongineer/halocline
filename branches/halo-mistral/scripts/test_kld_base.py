#!/usr/bin/env python3
"""CPU tests for the KLD base pipeline (no GPU, no model load).

    python3 -m unittest branches/halo-mistral/scripts/test_kld_base.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import generate_kld_base as G  # noqa: E402
import kld_from_logits as K  # noqa: E402

import numpy as np


def c_reference_row(logits, n_vocab):
    """Scalar transcription of llama.cpp tools/perplexity/perplexity.cpp log_softmax."""
    xs = [float(np.float32(v)) for v in logits]
    mx = xs[0]
    mn = xs[0]
    for v in xs[1:]:
        if v > mx:
            mx = v
        if v < mn:
            mn = v
    mx32 = float(np.float32(mx))
    mn32 = max(float(np.float32(mn)), float(np.float32(mx32 - 16.0)))
    se = 0.0
    for v in xs:
        se += float(np.float32(math.exp(float(np.float32(v - mx32)))))
    lse = float(np.float32(math.log(se)))
    min_lp = float(np.float32(float(np.float32(mn32 - mx32)) - lse))
    scale = float(np.float32(float(np.float32(mx32 - mn32)) / 65535.0))
    q = [0] * n_vocab
    if scale != 0:
        inv = float(np.float32(1.0 / scale))
        for i, v in enumerate(xs):
            if v > mn32:
                x = float(np.float32(inv * float(np.float32(v - mn32))))
                # nearest_int: add 2^23+2^22 in float32, read low mantissa minus 2^22
                val = float(np.float32(x + 12582912.0))
                bits = struct.unpack("<i", struct.pack("<f", val))[0]
                q[i] = (bits & 0x007FFFFF) - 0x00400000
    return scale, min_lp, q


class QuantRowTest(unittest.TestCase):
    def test_quant_row_matches_llama_cpp_reference(self):
        cases = [
            [0.0, 1.0, 2.0, -1.0, 5.5, -20.0, 3.25, 0.125],
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            [1.0, 1.0 + 1e-6, -15.9, 17.0, 0.0, -0.5, 0.25, 8.0],
            [1e-8, -1e-8, 3.0, 3.0001, -12.9, 0.0, 2.0, 7.0],
        ]
        for logits in cases:
            with self.subTest(logits=logits):
                scale, min_lp, q = K.quant_row(np.array(logits, dtype=np.float32), len(logits))
                rs, rm, rq = c_reference_row(logits, len(logits))
                self.assertAlmostEqual(float(scale), rs, delta=1e-7 if rs else 1e-12)
                self.assertAlmostEqual(float(min_lp), rm, delta=1e-6)
                self.assertEqual(q.tolist(), rq)

    def test_nearest_int_ties_and_limits(self):
        vals = np.array([0.0, 0.5, 1.5, 2.5, 3.5, 65534.0, 65535.0], dtype=np.float32)
        # add-const nearest_int rounds according to float32 addition, exactly as llama.cpp
        got = K.nearest_int_u16(vals).tolist()
        want = []
        for v in vals:
            val = float(np.float32(float(v) + 12582912.0))
            bits = struct.unpack("<i", struct.pack("<f", val))[0]
            want.append((bits & 0x007FFFFF) - 0x00400000)
        self.assertEqual(got, want)

    def test_real_base_layout_numbers(self):
        self.assertEqual(K.row_bytes(262144), 524296)
        self.assertEqual(K.base_bytes(512, 262144, 100, 256), 13369752820)
        self.assertEqual(K.base_bytes(512, 262144, 20, 256), 2673950580)
        self.assertEqual(K.base_bytes(512, 262144, 100, 256),
                         20 + 4 * 512 * 100 + 100 * 255 * 524296)


class BaseBuildTest(unittest.TestCase):
    def make_chunks(self, d: Path, n_ctx=4, n_chunk=2, first=2, n_vocab=8):
        d.mkdir(parents=True, exist_ok=True)
        (d / "chunks.json").write_text(json.dumps({
            "n_ctx": n_ctx, "n_chunk": n_chunk, "first": first, "n_vocab": n_vocab,
            "chunk0_head": [1, 2],
        }))
        chunks = []
        for k in range(n_chunk):
            ids = [1 + (k * n_ctx + i) % (n_vocab - 1) for i in range(n_ctx)]
            if k == 0:
                ids[:2] = [1, 2]
            chunks.append(ids)
            (d / f"chunk-{k:03d}.ids").write_text(",".join(map(str, ids)) + "\n")
        return chunks

    def make_raw(self, d: Path, chunks, n_ctx=4, n_vocab=8):
        d.mkdir(parents=True, exist_ok=True)
        for k, ids in enumerate(chunks):
            rows = []
            for pos in range(n_ctx):
                rows.append([float((k * 13 + pos * 3 + j * 7) % 17) / 8.0 - 1.0 for j in range(n_vocab)])
            arr = np.array(rows, dtype="<f4")
            arr.tofile(str(d / f"chunk-{k:03d}.f32"))
        return

    def test_small_base_header_tokens_rows_and_depth_check(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cd, rd = t / "chunks", t / "raw"
            chunks = self.make_chunks(cd)
            self.make_raw(rd, chunks)
            out = t / "tiny.kld"
            K.build(str(cd), str(rd), str(out), n_vocab=8, first=2, verbose=False)
            want = K.base_bytes(4, 8, 2, 2)
            self.assertEqual(out.stat().st_size, want)
            data = out.read_bytes()
            self.assertEqual(data[:8], b"_logits_")
            n_ctx, n_vocab, n_chunk = struct.unpack_from("<Iii", data, 8)
            self.assertEqual((n_ctx, n_vocab, n_chunk), (4, 8, 2))
            toks = struct.unpack_from("<8i", data, 20)
            self.assertEqual(list(toks), [x for c in chunks for x in c])
            # one scored row per chunk (n_ctx-1-first = 1), row bytes for n_vocab 8 = 24
            self.assertEqual(K.row_bytes(8), 24)
            # score first row of chunk 0 from raw file and compare scale/min_lp
            arr = np.fromfile(str(rd / "chunk-000.f32"), dtype="<f4").reshape(4, 8)
            scale, min_lp, q = K.quant_row(arr[2], 8)
            row0 = data[20 + 4 * 4 * 2:20 + 4 * 4 * 2 + 24]
            s, m = struct.unpack_from("<ff", row0, 0)
            self.assertEqual((s, m), (float(scale), float(min_lp)))
            self.assertEqual(list(struct.unpack_from("<8H", row0, 8)), q.tolist())
            r = subprocess.run([sys.executable, str(ROOT / "tools/depth_kld/depth_kld.py"), "check", str(out)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("ok  ", r.stdout)
            self.assertIn("stock base, n_ctx 4, scored from 2 (1 rows per chunk), 2 chunks, n_vocab 8", r.stdout)

    def test_odd_vocab_row_padding(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cd, rd = t / "chunks", t / "raw"
            chunks = self.make_chunks(cd, n_ctx=4, n_chunk=1, first=2, n_vocab=7)
            self.make_raw(rd, chunks, n_vocab=7)
            out = t / "odd.kld"
            K.build(str(cd), str(rd), str(out), n_vocab=7, first=2, verbose=False)
            self.assertEqual(K.row_bytes(7), 24)   # 4 header u16 + 8 padded u16 = 12 u16 = 24 bytes
            self.assertEqual(out.stat().st_size, K.base_bytes(4, 7, 1, 2))


class GenerateScriptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name)
        self.n_ctx, self.n_chunk, self.first, self.n_vocab = 4, 2, 2, 8
        self.cd = self.t / "chunks"
        self.cd.mkdir()
        (self.cd / "chunks.json").write_text(json.dumps({
            "n_ctx": self.n_ctx, "n_chunk": self.n_chunk, "first": self.first,
            "n_vocab": self.n_vocab, "chunk0_head": [1, 2],
        }))
        for k in range(self.n_chunk):
            ids = [1 if k == 0 and i == 0 else (2 if k == 0 and i == 1 else 1 + (k * self.n_ctx + i) % 7)
                   for i in range(self.n_ctx)]
            (self.cd / f"chunk-{k:03d}.ids").write_text(",".join(map(str, ids)))
        self.model = self.t / "model.halo"
        self.model.write_bytes(b"fake model")
        self.engine = self.t / "fake-engine"
        self.calls = self.t / "calls.log"
        self.engine.write_text(f"""#!/usr/bin/env python3
import argparse, pathlib, struct, sys
ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--tokens-file"); ap.add_argument("--max-new")
ap.add_argument("--max-context"); ap.add_argument("--diag-serial-prompt", action="store_true")
ap.add_argument("--diag-logits"); ap.add_argument("--gpu")
a = ap.parse_args()
chunk = int(pathlib.Path(a.tokens_file).stem.split("-")[1])
ids = [int(x) for x in pathlib.Path(a.tokens_file).read_text().strip().split(",")]
open({str(self.calls)!r}, "a").write(f"{{chunk}}\\n")
rows = []
for pos in range({self.n_ctx}):
    rows.append([float((chunk * 11 + pos * 5 + j * 3) % 13) / 8.0 - 0.5 for j in range({self.n_vocab})])
with open(a.diag_logits, "wb") as f:
    for row in rows:
        f.write(struct.pack("<{self.n_vocab}f", *row))
""")
        os.chmod(self.engine, 0o755)
        self.sha = hashlib.sha256(self.engine.read_bytes()).hexdigest()

    def run_script(self, *extra):
        cmd = [sys.executable, str(HERE / "generate_kld_base.py"),
               "--engine", str(self.engine), "--expected-engine-sha256", self.sha,
               "--model", str(self.model), "--chunks-dir", str(self.cd),
               "--raw-dir", str(self.t / "raw"), "--base-out", str(self.t / "out.kld"),
               "--manifest", str(self.t / "manifest.json"),
               "--n-vocab", str(self.n_vocab), "--start", "0", "--end", "2", *extra]
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_generate_resume_and_base(self):
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        raw = self.t / "raw"
        self.assertEqual((raw / "chunk-000.f32").stat().st_size, 4 * 8 * 4)
        self.assertEqual((raw / "chunk-001.f32").stat().st_size, 4 * 8 * 4)
        self.assertEqual((raw / "chunk-000.log").read_text().count("cmd:"), 1)
        self.assertEqual(self.calls.read_text().split(), ["0", "1"])
        base = (self.t / "out.kld").read_bytes()
        self.assertEqual(base[:8], b"_logits_")
        self.assertEqual(struct.unpack_from("<Iii", base, 8), (4, 8, 2))
        self.assertEqual(len(base), K.base_bytes(4, 8, 2, 2))
        state = json.loads((self.t / "manifest.json").read_text())
        self.assertEqual(state["engine_sha256"], self.sha)
        self.assertEqual(state["base"]["bytes"], len(base))
        self.assertEqual(state["base"]["sha256"], hashlib.sha256(base).hexdigest())
        self.assertEqual(state["base"]["check"], "ok")
        # resume: both chunks already exact size -> engine must not run again, base rebuilt
        self.calls.write_text("")
        r2 = self.run_script()
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertEqual(self.calls.read_text(), "")
        self.assertIn("2 skipped", r2.stdout)

    def test_partial_resume_runs_only_missing_chunk(self):
        # create chunk-000 valid exact size, chunk-001 missing
        raw = self.t / "raw"
        raw.mkdir()
        (raw / "chunk-000.f32").write_bytes(bytes(4 * 8 * 4))
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.calls.read_text().split(), ["1"])
        self.assertIn("1 generated, 1 skipped", r.stdout)
        self.assertEqual(len(Path(self.t / "out.kld").read_bytes()), K.base_bytes(4, 8, 2, 2))

    def test_wrong_engine_sha_refused_and_dry_run(self):
        cmd = [sys.executable, str(HERE / "generate_kld_base.py"),
               "--engine", str(self.engine), "--expected-engine-sha256", "0" * 64,
               "--model", str(self.model), "--chunks-dir", str(self.cd),
               "--raw-dir", str(self.t / "raw"), "--base-out", str(self.t / "out.kld"),
               "--n-vocab", str(self.n_vocab)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("engine sha256", r.stdout + r.stderr)
        r = self.run_script("--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("dry run", r.stdout)
        self.assertFalse((self.t / "raw" / "chunk-000.f32").exists())
        self.assertEqual(self.calls.exists(), False)

    def test_wrong_size_raw_is_kept_as_bad_and_regenerated(self):
        raw = self.t / "raw"
        raw.mkdir()
        (raw / "chunk-000.f32").write_bytes(b"short")
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        bad = list(raw.glob("chunk-000.f32.bad-*"))
        self.assertEqual(len(bad), 1)
        self.assertEqual(bad[0].read_bytes(), b"short")
        self.assertEqual((raw / "chunk-000.f32").stat().st_size, 4 * 8 * 4)


if __name__ == "__main__":
    unittest.main()
