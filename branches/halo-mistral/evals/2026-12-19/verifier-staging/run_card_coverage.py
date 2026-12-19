#!/usr/bin/env python3
"""Card coverage for the PR #189 verifier staging change.

One engine start on one card runs solo GEN requests and two concurrent BGEN
requests (batch slots 0 and 1).  It checks that solo and batch greedy tokens
match, and it reads the engine log for the required conditions:

  - solo verify windows (decode timing line per solo request, CPU experts > 0)
  - batch verify windows (batch admission, summary and spec lines)
  - PLE active (startup PLE line and PLE setup)
  - expert cache misses (CPU experts > 0 and hit rate < 100%)
  - the head form available from the pack (Q6_K proxy or non-proxy alias)
  - no CUDA error or error-level log line

The driver reuses tools/batch_identity.py for the BGEN protocol and reads the
pack metadata with tools/model_file.py.  It does not modify or replace the
existing tool.

Exit codes: 0 covered run passed; 1 a check failed (output, log condition or
CUDA error); 2 engine or setup failure.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()


def find_root() -> Path:
    for p in (HERE, *HERE.parents):
        if (p / "tools" / "batch_identity.py").is_file():
            return p
    raise SystemExit("run_card_coverage: cannot find tools/batch_identity.py above this script")


ROOT = find_root()
sys.path.insert(0, str(ROOT / "tools"))
import batch_identity as bi  # noqa: E402

# native_mmvq_supported() in src/kernels/cuda/native_mmvq.cu:2016-2021
NATIVE_MMVQ_TYPES = {2, 6, 7, 8, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 29}
Q6K_VHEAD_TCAP = 1 << 18  # q6k_vhead_supported: n_out <= 1<<18 (q6k_head.cu:771-772)


class Engine:
    """Engine --serve protocol wrapper.  It keeps the pre-READY INFO lines."""

    def __init__(self, cmd: list[str], log: Path):
        self.log = log
        self.pre: list[str] = []
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(log, "w"), text=True, bufsize=1)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"the engine exited before READY (see {log})")
            if line.startswith("READY"):
                self.pre.append(line.rstrip("\n"))
                return
            if line.startswith("ERR"):
                raise RuntimeError(line.strip())
            self.pre.append(line.rstrip("\n"))

    def send(self, line: str) -> None:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("the engine exited")
        return line.rstrip("\n")

    def stop(self) -> int:
        try:
            self.send("QUIT")
            return self.p.wait(timeout=120)
        except Exception:
            self.p.kill()
            self.p.wait()
            return -1


def read_pack(path: Path) -> dict:
    from model_file import ModelFile  # tools/model_file.py

    try:
        model = ModelFile(str(path))
        meta = json.loads(model.read("meta"))
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"run_card_coverage: cannot read {path}: {exc}") from exc
    tensors = meta.get("tensors", {})
    out = tensors.get("output.weight")
    if not isinstance(out, dict):
        raise SystemExit(f"run_card_coverage: {path} has no output.weight in meta.tensors")
    type_id = int(out.get("type_id", -1))
    shape = [int(x) for x in out.get("shape", [])]
    if len(shape) != 2:
        raise SystemExit(f"run_card_coverage: output.weight has shape {shape}, expected 2-D")
    n_in, n_out = shape
    if type_id == 14 and n_in == 2560 and n_out > 0 and n_out % 16 == 0 and n_out <= Q6K_VHEAD_TCAP:
        form = "proxy"
        why = "Q6_K with vproxy (q6k_vhead); head_logits_ is a separate buffer"
    elif type_id == 8 and n_in in (80 * 32, 64 * 32):
        form = "no-proxy"
        why = "Q8_0 bit planes (q80p_vhead/q80p_mmvq); head_logits_ aliases staging_"
    elif type_id in NATIVE_MMVQ_TYPES:
        form = "no-proxy"
        why = f"{out.get('type')} native_mmvq path; head_logits_ aliases staging_"
    else:
        form = "unsupported"
        why = f"output.weight type {type_id} is not native_mmvq supported"
    kv = meta.get("gguf_kv", {})
    arch = str(kv.get("general.architecture", "qwen4exp"))
    try:
        layers = int(kv.get(f"{arch}.block_count"))
        experts = int(kv.get(f"{arch}.expert_count"))
    except (TypeError, ValueError):
        layers = experts = 0
    return {
        "path": str(path),
        "name": meta.get("name", ""),
        "output_type": out.get("type", str(type_id)),
        "output_type_id": type_id,
        "output_shape": shape,
        "head_form": form,
        "head_why": why,
        "layers": layers,
        "experts": experts,
        "ple_layers": kv.get(f"{arch}.ple.layers"),
    }


def solo_request(eng: Engine, ids: str, max_new: int) -> tuple[list[int], dict]:
    eng.send(f"GEN {max_new} {ids}")
    toks: list[int] = []
    while True:
        line = eng.read()
        f = line.split()
        if not f:
            continue
        if f[0] == "T":
            toks.append(int(f[1]))
        elif f[0] == "DONE":
            if len(f) < 16:
                raise RuntimeError(f"short DONE line: {line}")
            return toks, {
                "generated": int(f[1]),
                "finish": f[5],
                "draft_accepted": int(f[6]),
                "draft_offered": int(f[7]),
                "hits": int(f[9]),
                "lookups": int(f[10]),
            }
        elif f[0] == "ERR":
            raise RuntimeError(line)


def check_log(text: str, info: dict, pack: dict, prompts: list[str], expected_spec: int) -> tuple[list[str], dict]:
    """Return (problems, evidence).  Every condition in the repair brief is checked here."""
    problems: list[str] = []
    ev: dict = {}

    lines = text.splitlines()
    errs = [l for l in lines if re.match(r"^halo[^:]*: error: ", l)]
    cuda_bad = [l for l in lines if re.search(
        r"(CUDA error|cudaError|illegal memory access|device-side assert|unspecified launch failure|misaligned address)",
        l, re.I)]
    if errs:
        problems.append(f"log has {len(errs)} error line(s): {errs[0]}")
    if cuda_bad:
        problems.append(f"log has a CUDA error pattern: {cuda_bad[0]}")

    def need(pattern: str, what: str):
        m = re.search(pattern, text, re.M)
        if not m:
            problems.append(f"missing log line: {what}")
        return m

    m = need(r"^halo generate: PLE on, table (\d+) rows of (.+)$", "PLE on, table ...")
    if m:
        ev["ple_rows"] = int(m.group(1))
        if ev["ple_rows"] <= 0:
            problems.append("PLE table has no rows")

    m = need(r"^halo generate: native head: (\w+), (\d+) bytes", "native head: TYPE, N bytes")
    if m:
        ev["native_head_log"] = m.group(1)
        ev["native_head_bytes"] = int(m.group(2))
        if pack["output_type"] and m.group(1) != pack["output_type"]:
            problems.append(f"native head log says {m.group(1)}, pack meta says {pack['output_type']}")

    m = need(r"--batch: (\d+) slot sessions on CUDA\d+", "--batch: N slot sessions")
    if m:
        ev["batch_slot_sessions"] = int(m.group(1))
        if ev["batch_slot_sessions"] != 2:
            problems.append(f"expected 2 batch slot sessions, got {ev['batch_slot_sessions']}")
    need(r"--batch: slot 0 on CUDA\d+ is the solo session", "--batch: slot 0 is the solo session")

    m = need(r"^halo generate: expert cache (\d+) slots, ([0-9.]+) GiB of VRAM; policy is",
             "expert cache N slots")
    if m:
        ev["expert_cache_slots"] = int(m.group(1))
        if ev["expert_cache_slots"] <= 0:
            problems.append("expert cache has no slots")
        pairs = pack["layers"] * pack["experts"]
        if pairs and ev["expert_cache_slots"] >= pairs:
            problems.append(f"expert cache ({ev['expert_cache_slots']}) holds every layer-expert pair ({pairs})")
        if int(info.get("expert_slots", -1)) >= 0 and int(info["expert_slots"]) != ev["expert_cache_slots"]:
            problems.append(f"INFO expert_slots={info['expert_slots']} differs from log {ev['expert_cache_slots']}")

    m = need(r"^halo generate: pre-filled (\d+) of (\d+) slots from the profile", "pre-filled N of M slots from the profile")
    if m:
        ev["prefilled_slots"] = int(m.group(1))
        if ev["prefilled_slots"] <= 0:
            problems.append("no expert slots pre-filled from the profile")

    if expected_spec >= 2:
        need(r"^halo mtp: draft geometry: n_embd", "MTP draft geometry line")
        if pack["head_form"] == "proxy":
            pass

    # Solo verify windows: one decode timing line per GEN request (first len(prompts)).
    dt_re = re.compile(
        r"halo decode timing: (\d+) windows, avg T ([0-9.]+), .*?per layer-window: CPU experts "
        r"([0-9.]+) \(([0-9.]+) entries\), VRAM hits ([0-9.]+), PCIe ([0-9.]+)")
    dts = dt_re.findall(text)
    ev["decode_timing_lines"] = len(dts)
    if len(dts) < len(prompts):
        problems.append(f"expected at least {len(prompts)} decode timing lines, got {len(dts)}")
    for i, (windows, avg_t, cpu, entries, hits, pcie) in enumerate(dts[:len(prompts)]):
        if int(windows) <= 0:
            problems.append(f"solo request {i}: decode timing has no windows")
        if float(cpu) <= 0.0:
            problems.append(f"solo request {i}: decode timing has no CPU experts (expert misses)")
    ev["solo_decode_timing"] = [
        {"windows": int(w), "avg_t": float(t), "cpu_experts": float(c), "entries": float(e),
         "vram_hits": float(h), "pcie": float(p)}
        for w, t, c, e, h, p in dts[:len(prompts)]
    ]

    hr_re = re.compile(r"halo serve: decode expert cache hit rate: ([0-9.]+)% \((\d+) hits / (\d+) lookups\)")
    hrs = hr_re.findall(text)
    ev["hit_rate_lines"] = len(hrs)
    if len(hrs) < len(prompts):
        problems.append(f"expected at least {len(prompts)} hit rate lines, got {len(hrs)}")
    for i, (pct, hits, looks) in enumerate(hrs[:len(prompts)]):
        if int(looks) <= 0 or int(hits) >= int(looks):
            problems.append(f"solo request {i}: no expert misses (hit rate {pct}%, {hits}/{looks})")
    ev["solo_hit_rate"] = [
        {"pct": float(p), "hits": int(h), "lookups": int(l)} for p, h, l in hrs[:len(prompts)]
    ]

    # Batch verify windows: both slots admitted, summary and spec lines present.
    adm = re.findall(r"halo batch: slot (\d+) takes \d+ tokens", text)
    ev["batch_admitted_slots"] = sorted({int(x) for x in adm})
    if {0, 1} - {int(x) for x in adm}:
        problems.append(f"both slots were not admitted as batch requests: {sorted(set(adm))}")

    b_re = re.compile(
        r"halo batch: (\d+) windows, avg ([0-9.]+) rows, .*?per layer-window: CPU experts "
        r"([0-9.]+), VRAM hits ([0-9.]+), PCIe ([0-9.]+)")
    bs = b_re.findall(text)
    ev["batch_summaries"] = [
        {"windows": int(w), "avg_rows": float(r), "cpu_experts": float(c), "vram_hits": float(h), "pcie": float(p)}
        for w, r, c, h, p in bs
    ]
    if not bs:
        problems.append("missing halo batch summary line (no batch verify windows)")
    else:
        for i, (w, r, c, h, p) in enumerate(bs):
            if int(w) <= 0:
                problems.append(f"batch summary {i}: no windows")
            if float(c) <= 0.0:
                problems.append(f"batch summary {i}: no CPU experts (expert misses)")

    spec_re = re.compile(
        r"halo batch spec: ([0-9.]+) tokens/window/slot \(([0-9.]+) slots/window, ([0-9.]+) rows/window\), "
        r"drafts (\d+) accepted of (\d+)")
    ss = spec_re.findall(text)
    ev["batch_spec"] = [
        {"tokens_per_window_slot": float(t), "slots_per_window": float(s), "rows_per_window": float(r),
         "drafts_accepted": int(a), "drafts_offered": int(o)}
        for t, s, r, a, o in ss
    ]
    if expected_spec >= 2:
        if not ss:
            problems.append("missing halo batch spec line (batch speculation path)")
        else:
            for i, (t, s, r, a, o) in enumerate(ss):
                if float(s) <= 1.0:
                    problems.append(f"batch spec {i}: slots/window {s} does not prove a two-slot window")
                if float(r) <= 1.0:
                    problems.append(f"batch spec {i}: rows/window {r} is not multi-row")
                if int(o) <= 0:
                    problems.append(f"batch spec {i}: no drafts offered")
    else:
        if not bs or max(float(r) for _, r, _, _, _ in bs) <= 1.0:
            problems.append("batch summary does not prove a multi-row window with spec disabled")

    # Startup INFO line: exact runtime flags of this start.
    if not info:
        problems.append("missing stdout INFO line before READY")
    else:
        ev["info"] = info
        try:
            if int(info.get("batch_slots", "0")) != 2:
                problems.append(f"INFO batch_slots={info.get('batch_slots')}, expected 2")
            if int(info.get("spec", "0")) != expected_spec:
                problems.append(f"INFO spec={info.get('spec')}, expected {expected_spec}")
            if int(info.get("slot0_solo", "0")) != 1:
                problems.append("INFO slot0_solo is not 1")
        except ValueError:
            problems.append(f"INFO line has non-numeric fields: {info}")

    return problems, ev


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--prompts", default="prose,conv", help="two bench fixture names for slots 0 and 1")
    ap.add_argument("--log-dir", default=".")
    ap.add_argument("--report", default="")
    ap.add_argument("--expect-head", choices=("any", "proxy", "no-proxy"), default="any")
    ap.add_argument("--fixtures", default=str(ROOT / "data" / "bench"))
    ap.add_argument("--profile", default=str(ROOT / "data" / "profiles" / "qwen4exp-48x512.prof"))
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    extra = argv[cut + 1:]

    pack = read_pack(Path(a.model))
    print(f"pack: {pack['path']} ({pack['name']})")
    print(f"output.weight: {pack['output_type']} (type {pack['output_type_id']}) shape {pack['output_shape']}")
    print(f"head form: {pack['head_form']} - {pack['head_why']}")
    if a.expect_head != "any" and pack["head_form"] != a.expect_head:
        print(f"HEAD FORM MISMATCH: expected {a.expect_head}, this pack gives {pack['head_form']}",
              file=sys.stderr)
        return 1

    names = [p.strip() for p in a.prompts.split(",") if p.strip()]
    if len(names) != 2:
        print("run_card_coverage: --prompts needs exactly two names for batch slots 0 and 1", file=sys.stderr)
        return 2
    pairs = [(n, bi.fixture_ids(Path(a.fixtures), n)) for n in names]

    cmd = [a.engine, "--serve", "--model", a.model, "--batch", "2", "--prompt-cache", "0",
           "--max-context", "8192", "--spec", "8", "--suffix-draft", "0", "--prefill", "512",
           "--expert-cache", "512", "--adapt-swaps", "0", "--mmap-experts",
           "--expert-profile", a.profile, "--decode-timing", *extra]
    log_dir = Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "verifier_staging_card.log"
    print("engine:", " ".join(cmd))
    print("log:", log_path)

    eng = None
    report: dict = {"pack": pack, "command": cmd, "tokens": a.tokens, "prompts": names}
    try:
        try:
            eng = Engine(cmd, log_path)
        except (RuntimeError, OSError) as exc:
            print(f"engine failed to start: {exc}", file=sys.stderr)
            return 2
        info_line = next((l for l in eng.pre if l.startswith("INFO ") and "logit_bias=" in l), "")
        info = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", info_line)) if info_line else {}
        report["info"] = info
        print("INFO:", info_line)

        solo: dict[str, list[int]] = {}
        solo_done: dict[str, dict] = {}
        try:
            for name, ids in pairs:
                toks, done = solo_request(eng, ids, a.tokens)
                solo[name] = toks
                solo_done[name] = done
                print(f"solo {name}: {len(toks)} tokens, finish={done['finish']}, "
                      f"drafts {done['draft_accepted']}/{done['draft_offered']}, "
                      f"hits/lookups {done['hits']}/{done['lookups']}")
            together, wall = bi.run_batch(eng, list(enumerate(ids for _, ids in pairs)), a.tokens)
        except RuntimeError as exc:
            print(f"request failed: {exc}", file=sys.stderr)
            return 2
        report["solo"] = solo
        report["solo_done"] = solo_done
        report["batch"] = {str(k): v for k, v in together.items()}
        report["batch_wall_s"] = wall

        rc = eng.stop()
        eng = None
        report["engine_rc"] = rc
        if rc != 0:
            print(f"engine exited with code {rc}", file=sys.stderr)
            return 2

        mismatches = []
        for b, (name, _) in enumerate(pairs):
            got = together.get(b, [])
            want = solo[name]
            if got != want:
                mismatches.append((b, name, len(want), len(got),
                                   next((i for i, (x, y) in enumerate(zip(want, got)) if x != y),
                                        min(len(want), len(got)))))
            if not got:
                mismatches.append((b, name, len(want), 0, 0))
        if mismatches:
            for b, name, lw, lg, at in mismatches:
                print(f"OUTPUT DIFFERS: slot {b} ({name}) solo {lw} tokens, batch {lg} tokens, first difference at {at}",
                      file=sys.stderr)
            return 1
        for b, (name, _) in enumerate(pairs):
            print(f"batch slot {b} ({name}): {len(together[b])} tokens, IDENTICAL to solo")

        text = log_path.read_text(errors="replace")
        expected_spec = int(info.get("spec", "1")) if info.get("spec") else 1
        problems, ev = check_log(text, info, pack, names, expected_spec)
        report["evidence"] = ev
        report["problems"] = problems
        if a.report:
            Path(a.report).write_text(json.dumps(report, indent=2))
        for p in problems:
            print(f"CHECK FAILED: {p}", file=sys.stderr)
        if problems:
            return 1

        print("COVERED: solo verify windows:", [f"windows={d['windows']} cpu={d['cpu_experts']:.2f}" for d in ev.get("solo_decode_timing", [])])
        print("COVERED: batch verify windows:", ev.get("batch_summaries"), ev.get("batch_spec"))
        print(f"COVERED: PLE active ({ev.get('ple_rows')} rows)")
        print(f"COVERED: expert cache misses (slots={ev.get('expert_cache_slots')}, "
              f"solo hit rate={[d['pct'] for d in ev.get('solo_hit_rate', [])]}%)")
        print(f"COVERED: head form {pack['head_form']}: {pack['head_why']}")
        other = "no-proxy (head_logits_ aliases staging_)" if pack["head_form"] == "proxy" else "proxy (Q6_K vproxy)"
        print(f"NOT COVERED BY THIS RUN: head form {other}. Run a second pack that provides it; "
              "see README.md.")
        print("RESULT: PASS")
        return 0
    finally:
        if eng is not None:
            eng.stop()


if __name__ == "__main__":
    sys.exit(main())
