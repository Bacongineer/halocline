"""Make the Flash-Next draft64 eval pack from a stock MTP pack. Never replace an existing output."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from importlib import import_module
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))
model_file = import_module("model_file")

IDS = TOOLS / "draft_vocab/data/qwen38-27b-wikitext103-src-n65536.bin"
IDS_SHA256 = "cc76832ac74ef8b42439d4ca9ca46084630c25a51cc5fcaeff7b00d7ddff7cd1"
# Hash the ordered token strings, not just the vocabulary size. Equal sizes need not mean equal token IDs.
TOKENS_SHA256 = "5ee0f927bcaa4b9fe85c244776ae9487468e427f83e053fc81f2a186f14936a3"
SECTION = "mtp/draft_vocab"


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def make_variant(stock, output):
    if os.path.lexists(output):
        raise ValueError(f"output already exists: {output}")
    ids = IDS.read_bytes()
    if hashlib.sha256(ids).hexdigest() != IDS_SHA256:
        raise ValueError("the shipped draft64 ID list does not match this eval")
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory)
        pack = work / "variant.halo"
        subprocess.run(["cp", "--reflink=auto", "--", stock, pack], check=True)
        pack.chmod(0o600)
        original = model_file.ModelFile(str(pack))
        if not {"meta", "mtp/dense", "mtp/dense.index", "mtp/experts"} <= set(original.names()):
            raise ValueError("expected a complete Flash-Next MTP pack")
        if not original.verify("meta"):
            raise ValueError("stock metadata failed its section checksum")
        meta = json.loads(original.read("meta"))
        kv = meta["gguf_kv"]
        if kv.get("general.architecture") != "qwen4exp" or kv.get("tokenizer.ggml.pre") != "qwen35":
            raise ValueError("expected the Flash-Next architecture and pre-tokenizer")
        if hashlib.sha256(compact(kv["tokenizer.ggml.tokens"])).hexdigest() != TOKENS_SHA256:
            raise ValueError("token IDs differ from the tested Flash-Next vocabulary")
        if SECTION in original.sections or meta["mtp"].get("draft_vocab") is not False:
            raise ValueError("expected a stock pack without a draft vocabulary")
        meta["mtp"]["draft_vocab"] = True
        model_file.append_section(str(pack), SECTION, str(IDS), compact(meta), str(work / "undo"))
        result = model_file.ModelFile(str(pack))
        if result.read(SECTION) != ids or not result.verify("meta") or not result.verify(SECTION):
            raise ValueError("draft64 pack failed its section checks")
        # Both paths share a filesystem. The link publishes a complete file and cannot overwrite another file.
        os.link(pack, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        make_variant(args.stock, args.output)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(args.output)
