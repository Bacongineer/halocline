#!/usr/bin/env python3
"""Packs an installed tree into the release archive halocline-<tag>-linux-x64.tar.gz, with its SHA-256 and a build record.

Install first, then pack the prefix:

    cmake --install build --prefix stage
    python tools/package_release.py --tag v0.5.0 --prefix stage [--out dist]

The archive holds one top-level directory, halocline-<tag>-linux-x64/, laid out as the prefix: bin/ (halocline,
halocline-bench, halocline-probe, halocline-vision), lib/halocline/ (the server, its Python tools, the expert profiles
and bench fixtures, requirements.txt) and share/doc/halocline/. lib/halocline/BUILD.txt records the tag, the commit and
the toolchain. No CUDA libraries and no Python environment are packed. Writes <archive>.sha256 beside it and prints the
archive's path.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path

EXECUTABLES = ("halocline", "halocline-bench", "halocline-probe", "halocline-vision")
REQUIRED = ("lib/halocline/serve/server.py", "lib/halocline/requirements.txt", "lib/halocline/tools/model_file.py",
            "share/doc/halocline/LICENSE")
SKIP_SUFFIXES = (".pyc",)
ROOT = Path(__file__).resolve().parents[1]


def run(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_record(tag: str, root: Path, build: Path | None) -> str:
    """The tag, the commit and the toolchain the binaries were built with (from the build's CMakeCache.txt)."""
    cache = {}
    f = build / "CMakeCache.txt" if build else None
    if f and f.is_file():
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"(CMAKE_CUDA_COMPILER_VERSION|CMAKE_CXX_COMPILER_VERSION|CMAKE_CUDA_ARCHITECTURES|"
                         r"CMAKE_BUILD_TYPE|HALO_MODELS):[A-Z]+=(.*)", line)
            if m:
                cache[m.group(1)] = m.group(2)
    lines = [f"tag {tag}", f"commit {run('git', '-C', str(root), 'rev-parse', 'HEAD')}"]
    lines += [f"{k} {v}" for k, v in sorted(cache.items())]
    return "\n".join(lines) + "\n"


def members(prefix: Path) -> list[tuple[Path, str, bool]]:
    """(source, path inside the top directory, executable) for every file of the prefix, in a fixed order."""
    for name in EXECUTABLES:
        if not (prefix / "bin" / name).is_file():
            sys.exit(f"package_release: {prefix / 'bin' / name} is missing; run cmake --install first")
    for rel in REQUIRED:
        if not (prefix / rel).is_file():
            sys.exit(f"package_release: {prefix / rel} is missing; run cmake --install first")
    out = []
    for p in sorted(prefix.rglob("*")):
        if p.is_file() and p.suffix not in SKIP_SUFFIXES and "__pycache__" not in p.parts:
            rel = p.relative_to(prefix).as_posix()
            out.append((p, rel, rel.startswith("bin/")))
    return out


def leaks(prefix: Path, needles: list[bytes]) -> list[str]:
    """Files under `prefix` that contain any of `needles` (absolute paths of the machine that built them)."""
    found = []
    for f in sorted(prefix.rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            data = f.read_bytes()
            if any(n and n in data for n in needles):
                found.append(f.relative_to(prefix).as_posix())
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True, help="the release tag, v<major>.<minor>.<patch>")
    ap.add_argument("--prefix", required=True, type=Path, help="the cmake --install prefix to pack")
    ap.add_argument("--build", type=Path, default=None, help="the build directory, for the toolchain record")
    ap.add_argument("--out", type=Path, default=Path("dist"))
    ap.add_argument("--root", type=Path, default=ROOT, help="the source tree (its CMakeLists version must match)")
    a = ap.parse_args()
    if not re.fullmatch(r"v\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?", a.tag):
        sys.exit(f"package_release: tag {a.tag!r} is not of the form v0.5.0")
    version = re.search(r"project\(halocline VERSION (\S+)", (a.root / "CMakeLists.txt").read_text(encoding="utf-8"))
    if not version or a.tag[1:].split("-")[0] != version.group(1):
        sys.exit(f"package_release: tag {a.tag} does not match the CMakeLists version {version and version.group(1)}")
    prefix = a.prefix.resolve()
    files = members(prefix)
    # a release names no path of this machine: build with -DHALO_PORTABLE=ON (the source tree's path, the home folder)
    import getpass
    needles = [str(a.root.resolve()).encode(), f"/home/{getpass.getuser()}/".encode()]
    bad = leaks(prefix, needles)
    if bad:
        sys.exit("package_release: these files name a path of this machine (configure with -DHALO_PORTABLE=ON): "
                 + ", ".join(bad[:8]))
    top = f"halocline-{a.tag}-linux-x64"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{top}.tar.gz"

    def info(name: str, size: int, exe: bool) -> tarfile.TarInfo:
        i = tarfile.TarInfo(f"{top}/{name}")
        i.size, i.mode, i.mtime = size, 0o755 if exe else 0o644, 0
        i.uid = i.gid = 0
        i.uname = i.gname = "root"
        return i

    with tarfile.open(path, "w:gz") as t:
        for src, rel, exe in files:
            with open(src, "rb") as f:
                t.addfile(info(rel, src.stat().st_size, exe), f)
        record = build_record(a.tag, a.root, a.build).encode()
        t.addfile(info("lib/halocline/BUILD.txt", len(record), False), io.BytesIO(record))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (a.out / f"{top}.tar.gz.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
