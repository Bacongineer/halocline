"""Tests for mtp_fetch.py against a fake checkpoint behind a mocked urlopen: range checks, sha256 verification and refetch,
inventory revisions.

    python -m unittest discover -s tools/convert -p test_mtp_fetch.py"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "convert"))
import mtp_fetch as M  # noqa: E402


def shard(tensors):
    """A safetensors file: [u64 header length][JSON header][data]."""
    header, data = {}, b""
    for name, blob in tensors:
        header[name] = {"dtype": "BF16", "shape": [len(blob) // 2], "data_offsets": [len(data), len(data) + len(blob)]}
        data += blob
    h = json.dumps(header).encode()
    return struct.pack("<Q", len(h)) + h + data


A, B, X = bytes(range(64)), bytes(range(100, 164)) * 2, b"\x07" * 48
FILES = {"model-1.safetensors": shard([("model.x", X), ("mtp.a", A)]), "model-2.safetensors": shard([("mtp.b", B)])}
INDEX = json.dumps({"weight_map": {"model.x": "model-1.safetensors", "mtp.a": "model-1.safetensors",
                                   "mtp.b": "model-2.safetensors"}}).encode()
HASHES = {"mtp.a": hashlib.sha256(A).hexdigest(), "mtp.b": hashlib.sha256(B).hexdigest()}


class Response(io.BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status, self.headers = status, headers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Mirror:
    """urlopen for the fake checkpoint. `ignore_range`: answer 200 with the whole file (`cut`: cut to length);
    `wrong`: flip these tensors' bytes."""

    def __init__(self, ignore_range=False, cut=False, wrong=()):
        self.ignore_range, self.cut, self.wrong, self.ranges = ignore_range, cut, set(wrong), []

    def __call__(self, req, timeout=None):
        name = req.full_url.rsplit("/", 1)[1]
        body = INDEX if name == "model.safetensors.index.json" else FILES[name]
        rng = req.get_header("Range")
        if rng is None:
            return Response(body, 200, {"Content-Length": str(len(body))})
        a, b = map(int, rng.split("=")[1].split("-"))
        self.ranges.append((name, a, b))
        if self.ignore_range:
            return Response(body[:b - a + 1] if self.cut else body, 200, {})
        part = body[a:b + 1]
        if any(t in self.wrong and self.span(name, t) == (a, b) for t in ("mtp.a", "mtp.b")):
            part = bytes(x ^ 0xFF for x in part)
        return Response(part, 206, {"Content-Range": "bytes %d-%d/%d" % (a, b, len(body))})

    @staticmethod
    def span(name, tensor):
        raw = FILES[name]
        n = struct.unpack("<Q", raw[:8])[0]
        meta = json.loads(raw[8:8 + n]).get(tensor)
        return (8 + n + meta["data_offsets"][0], 8 + n + meta["data_offsets"][1] - 1) if meta else None


class FetchCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.patches = [mock.patch.object(M, "SHA256", HASHES), mock.patch.object(M.time, "sleep", lambda s: None),
                        mock.patch.object(M, "REPO", M.PINNED)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def fetch(self, mirror):
        with mock.patch.object(M.urllib.request, "urlopen", mirror), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            M.fetch(str(self.out), None)
        return err.getvalue()

    def tensor(self, name):
        return (self.out / "tensors" / (name + ".bin")).read_bytes()


class Ranges(FetchCase):
    def test_check_range(self):
        M.check_range(206, "bytes 10-19/100", 10, 19)
        for status, cr in ((200, None), (200, "bytes 10-19/100"), (206, "bytes 0-9/100"), (206, None)):
            with self.subTest(status=status, cr=cr), self.assertRaises(IOError):
                M.check_range(status, cr, 10, 19)

    def test_a_mirror_that_ignores_range_is_refused(self):
        for cut in (False, True):                 # the whole file, or cut to the asked length (such a proxy)
            with self.subTest(cut=cut), mock.patch.object(M.urllib.request, "urlopen", Mirror(True, cut)), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(IOError, "not honoured"):
                M.get(M.REPO + "model-1.safetensors", 8, 15)

    def test_fetch_from_an_honest_mirror(self):
        self.fetch(Mirror())
        self.assertEqual((self.tensor("mtp.a"), self.tensor("mtp.b")), (A, B))
        manifest = json.loads((self.out / "mtp-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({r["name"]: r["sha256"] for r in manifest}, HASHES)
        self.assertEqual(M.verify(str(self.out)), [])

    def test_wrong_bytes_are_fetched_again_once_then_refused(self):
        self.fetch(Mirror())
        bad = bytes(len(A))                       # an install a bad mirror corrupted: right size, wrong bytes
        (self.out / "tensors" / "mtp.a.bin").write_bytes(bad)
        self.assertEqual(M.verify(str(self.out)), ["mtp.a"])
        err = self.fetch(Mirror())                # fetch runs again: the bad one is fetched again
        self.assertIn("mtp.a: wrong bytes", err)
        self.assertEqual(self.tensor("mtp.a"), A)
        self.assertEqual(M.verify(str(self.out)), [])
        os.remove(self.out / "tensors" / "mtp.b.bin")
        with self.assertRaises(SystemExit) as cm:
            self.fetch(Mirror(wrong={"mtp.b"}))     # a source that keeps sending wrong data
        self.assertIn("is not the checkpoint's", str(cm.exception))
        self.assertFalse((self.out / "tensors" / "mtp.b.bin").exists())

    def test_an_inventory_from_another_revision_is_read_again(self):
        self.fetch(Mirror())
        inv = json.loads((self.out / "mtp-inventory.json").read_text(encoding="utf-8"))
        inv["repo"] = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/"
        for r in inv["tensors"]:
            r["start"] += 1                        # that revision's ranges: not this one's
            r["end"] += 1
        (self.out / "mtp-inventory.json").write_text(json.dumps(inv), encoding="utf-8")
        (self.out / "tensors" / "mtp.b.bin").write_bytes(B[:10])     # half a tensor from that revision
        mirror = Mirror()
        self.fetch(mirror)
        self.assertEqual(json.loads((self.out / "mtp-inventory.json").read_text(encoding="utf-8"))["repo"], M.REPO)
        self.assertEqual((self.tensor("mtp.a"), self.tensor("mtp.b")), (A, B))
        fetched = [r for r in mirror.ranges if r[2] - r[1] + 1 in (len(A), len(B))]
        self.assertEqual(fetched, [("model-2.safetensors",) + Mirror.span("model-2.safetensors", "mtp.b")],
                         "mtp.a was right and is kept; mtp.b is fetched whole")

    def test_verify_keeps_its_verdict_and_skips_other_revisions(self):
        self.fetch(Mirror())
        self.assertEqual(M.verify(str(self.out)), [])
        stamps = json.loads((self.out / "tensors" / "verified.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(stamps), ["mtp.a", "mtp.b"])
        with mock.patch.object(M, "sha256_of", side_effect=AssertionError("hashed an unchanged file")):
            self.assertEqual(M.verify(str(self.out)), [])
        with mock.patch.object(M, "REPO", "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/"):
            (self.out / "tensors" / "mtp.a.bin").write_bytes(b"x")
            self.assertEqual(M.verify(str(self.out)), [])          # --revision: other hashes
        self.assertEqual(M.verify(str(self.out)), ["mtp.a"])
        self.assertEqual(M.verify(str(self.out / "nothing")), [])


def raw_shard(entries):
    """A safetensors file whose header is given as (name, blob, dtype, shape), so a shape can disagree with its bytes."""
    header, data = {}, b""
    for name, blob, dtype, shape in entries:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(blob)]}
        data += blob
    h = json.dumps(header).encode()
    return struct.pack("<Q", len(h)) + h + data


class LocalSource(unittest.TestCase):
    """--local-dir reads a checkpoint directory and never opens a socket; verify uses the written manifest."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.src = self.base / "ckpt"
        self.src.mkdir()
        for name, body in FILES.items():
            (self.src / name).write_bytes(body)
        (self.src / "model.safetensors.index.json").write_bytes(INDEX)
        self.out = self.base / "out"
        self.repo = M.REPO

    def tearDown(self):
        M.REPO = self.repo
        self.tmp.cleanup()

    def run_cli(self, *argv):
        with mock.patch.object(sys, "argv", ["mtp_fetch.py", *argv]), \
                mock.patch.object(M.urllib.request, "urlopen", side_effect=AssertionError("network in local mode")), \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            M.main()
        return out.getvalue()

    def tensor(self, name):
        return (self.out / "tensors" / (name + ".bin")).read_bytes()

    def test_inventory_names_the_directory_and_only_the_mtp_tensors(self):
        text = self.run_cli("inventory", "--local-dir", str(self.src), "--out", str(self.out))
        self.assertFalse(M.pinned(), "a local checkpoint has no pinned revision")
        inv = json.loads((self.out / "mtp-inventory.json").read_text(encoding="utf-8"))
        self.assertEqual(inv["repo"], M.local_repo(str(self.src)))
        self.assertEqual(inv["total_bytes"], len(A) + len(B))
        start_a, end_a = Mirror.span("model-1.safetensors", "mtp.a")
        self.assertEqual(inv["tensors"], [
            dict(name="mtp.a", shard="model-1.safetensors", dtype="BF16", shape=[len(A) // 2],
                 start=start_a, end=end_a, bytes=len(A)),
            dict(name="mtp.b", shard="model-2.safetensors", dtype="BF16", shape=[len(B) // 2],
                 start=Mirror.span("model-2.safetensors", "mtp.b")[0],
                 end=Mirror.span("model-2.safetensors", "mtp.b")[1], bytes=len(B))])
        self.assertIn("| `mtp.a` | BF16 | %d |" % (len(A) // 2), text)
        self.assertTrue((self.out / "mtp-inventory.md").is_file())

    def test_fetch_extracts_the_exact_bytes_and_writes_the_manifest(self):
        self.run_cli("fetch", "--local-dir", str(self.src), "--out", str(self.out))
        self.assertEqual((self.tensor("mtp.a"), self.tensor("mtp.b")), (A, B))
        self.assertFalse((self.out / "tensors" / "model.x.bin").exists(), "a non-mtp tensor is not written")
        rows = {r["name"]: r for r in json.loads((self.out / "mtp-manifest.json").read_text(encoding="utf-8"))}
        self.assertEqual(rows["mtp.a"], {
            "name": "mtp.a", "shard": "model-1.safetensors", "dtype": "BF16", "shape": [len(A) // 2],
            "start": Mirror.span("model-1.safetensors", "mtp.a")[0],
            "end": Mirror.span("model-1.safetensors", "mtp.a")[1],
            "bytes": len(A), "file": "tensors/mtp.a.bin", "sha256": hashlib.sha256(A).hexdigest()})
        self.assertEqual(rows["mtp.b"]["file"], "tensors/mtp.b.bin")

    def test_verify_is_offline_and_catches_a_corrupt_tensor(self):
        self.run_cli("fetch", "--local-dir", str(self.src), "--out", str(self.out))
        M.REPO = M.PINNED                      # a fresh `verify --out` does not know how the directory was filled
        with mock.patch.object(M.urllib.request, "urlopen", side_effect=AssertionError("verify opened a socket")):
            self.assertEqual(M.verify(str(self.out)), [])
            path = self.out / "tensors" / "mtp.a.bin"
            data = bytearray(path.read_bytes())
            data[0] ^= 0xFF
            path.write_bytes(data)             # the same size, so only the hash can see it
            self.assertEqual(M.verify(str(self.out)), ["mtp.a"])
        self.assertEqual(M.verify(str(self.out / "nothing")), [])

    def test_a_header_shape_that_does_not_match_its_bytes_is_refused(self):
        (self.src / "model-1.safetensors").write_bytes(
            raw_shard([("mtp.a", b"\0" * 8, "BF16", [8])]))   # 8 values of BF16 are 16 bytes, not 8
        (self.src / "model-2.safetensors").unlink()
        (self.src / "model.safetensors.index.json").write_bytes(
            json.dumps({"weight_map": {"mtp.a": "model-1.safetensors"}}).encode())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            self.run_cli("inventory", "--local-dir", str(self.src), "--out", str(self.out))
        self.assertIn("is 16 bytes", str(cm.exception))

    def test_a_missing_index_is_an_error(self):
        (self.src / "model.safetensors.index.json").unlink()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(IOError) as cm:
            self.run_cli("inventory", "--local-dir", str(self.src), "--out", str(self.out))
        self.assertIn("model.safetensors.index.json", str(cm.exception))


class Pinned(unittest.TestCase):
    def test_every_tensor_has_a_hash(self):
        self.assertEqual(len(M.SHA256), 31)
        for name, h in M.SHA256.items():
            self.assertTrue(name.startswith("mtp."))
            self.assertRegex(h, "^[0-9a-f]{64}$")
        self.assertIn(M.PINNED_REVISION, M.PINNED)


if __name__ == "__main__":
    unittest.main()
