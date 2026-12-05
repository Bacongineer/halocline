"""The release archive is the cmake --install prefix under one top directory, with a SHA-256 file and a build record.

    python3 -m unittest tools.test_package_release

The prefix is synthetic: the test writes the files the script requires, packs them, and reads the archive. No build.
"""
import contextlib
import hashlib
import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tools.package_release as pkg


class PackageRelease(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name).resolve()
        self.root, self.prefix, self.out = base / "src", base / "stage", base / "dist"
        self.root.mkdir()
        (self.root / "CMakeLists.txt").write_text("project(halocline VERSION 0.5.0 LANGUAGES C CXX CUDA)\n")
        for name in pkg.EXECUTABLES:
            p = self.prefix / "bin" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("#!/bin/sh\n")
            p.chmod(0o755)
        for rel in pkg.REQUIRED + ("lib/halocline/data/profiles/p.prof", "lib/halocline/serve/__pycache__/x.pyc"):
            p = self.prefix / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x\n")

    def tearDown(self):
        self.tmp.cleanup()

    def pack(self, tag="v0.5.0"):
        argv = ["package_release.py", "--tag", tag, "--prefix", str(self.prefix), "--root", str(self.root),
                "--out", str(self.out)]
        printed = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(printed):
            code = pkg.main()
        return code, printed.getvalue().strip()

    def test_archive_is_the_prefix_with_a_checksum(self):
        code, printed = self.pack()
        archive = self.out / "halocline-v0.5.0-linux-x64.tar.gz"
        self.assertEqual((code, printed), (0, str(archive)))
        top = "halocline-v0.5.0-linux-x64"
        with tarfile.open(archive) as t:
            names = set(t.getnames())
            self.assertEqual(t.getmember(f"{top}/bin/halocline").mode, 0o755)
            self.assertEqual(t.getmember(f"{top}/lib/halocline/serve/server.py").mode, 0o644)
            self.assertIn(f"{top}/lib/halocline/BUILD.txt", names)
            self.assertNotIn(f"{top}/bin/halo", names)                         # no alias
            self.assertFalse(any("__pycache__" in n for n in names))
            record = t.extractfile(f"{top}/lib/halocline/BUILD.txt").read().decode()
            self.assertTrue(record.startswith("tag v0.5.0\n"))
        line = (self.out / "halocline-v0.5.0-linux-x64.tar.gz.sha256").read_text()
        self.assertEqual(line, f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n")

    def test_a_file_naming_the_source_tree_is_refused(self):
        (self.prefix / "bin" / "halocline").write_bytes(b"\x7fELF..." + str(self.root).encode() + b"/src/x.cu")
        with self.assertRaises(SystemExit) as e:
            self.pack()
        self.assertIn("HALO_PORTABLE", str(e.exception))

    def test_a_tag_that_is_not_the_cmake_version_is_refused(self):
        with self.assertRaises(SystemExit):
            self.pack("v0.4.1")

    def test_a_prefix_without_the_server_is_refused(self):
        (self.prefix / "lib/halocline/serve/server.py").unlink()
        with self.assertRaises(SystemExit):
            self.pack()


if __name__ == "__main__":
    unittest.main()
