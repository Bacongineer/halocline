#!/usr/bin/env python3
"""Summarize the pcie-frac / pool-workers runs of this directory into summary.json.

For every run: the decode tok/s per fixture (bench.json), the engine's pcie_frac, pool workers and expert slots, and,
where --decode-timing was on, the per-fixture window split and the per-layer-window CPU experts, VRAM hits and PCIe
experts (engine.log). The CPU pool's read rate is computed from the timing line: CPU experts per layer-window x the
layers x the mean bytes of an expert outside the VRAM cache (the page-locked complement over the experts it holds),
over the pool's CPU time per window. Run from the repository root:

    python3 evals/2026-12-06/pcie-frac-cpu-matrix/analyze.py
"""
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIMING = re.compile(
    r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = verify ([\d.]+) "
    r"\(GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+) \[plan [\d.]+ actq [\d.]+ jobs [\d.]+ CPU ([\d.]+)\].*"
    r"CPU experts ([\d.]+) \(([\d.]+) entries\), VRAM hits ([\d.]+), PCIe ([\d.]+)")
COMPLEMENT = re.compile(r"allocating ([\d.]+) GiB page-locked cache complement")
SLOTS = re.compile(r"expert cache (\d+) slots")
LAYERS, EXPERTS = 48, 512          # Qwen3.8-Flash-Next: 48 MoE layers of 512 experts (docs/models)
FIXTURES = ("conv", "struct", "prose")


def run(d: Path) -> dict | None:
    bj = d / "bench.json"
    if not bj.is_file() or bj.stat().st_size == 0:
        return None
    b = json.loads(bj.read_text())
    e = b["engine_info"]
    out = {
        "name": d.name,
        "group": d.parent.name,
        "pcie_frac": float(e["pcie_frac"]),
        "pool_workers": int(e["pool_workers"]),
        "expert_slots": int(e["expert_slots"]),
        "engine_args": b["engine_args"],
        "tps": {r["test"].split()[-1]: r["tok_s_mean"] for r in b["summary"]},
        "hit_pct": {r["test"].split()[-1]: r["hit_pct"] for r in b["results"]},
    }
    log = (d / "engine.log").read_text(errors="replace") if (d / "engine.log").is_file() else ""
    m = COMPLEMENT.search(log)
    s = SLOTS.search(log)
    if m and s:
        comp_bytes = float(m.group(1)) * 2**30
        out["complement_gib"] = float(m.group(1))
        out["mean_miss_bytes"] = comp_bytes / (LAYERS * EXPERTS - int(s.group(1)))
    timings = [TIMING.search(line) for line in log.splitlines()]
    timings = [t for t in timings if t]
    if timings:
        out["timing"] = {}
        for fx, t in zip(FIXTURES, timings):
            g = [float(x) for x in t.groups()]
            row = {"windows": int(g[0]), "ms_per_window": g[3], "verify_ms": g[4], "gpu_wait_ms": g[5],
                   "host_ms": g[6], "cpu_ms": g[7], "cpu_experts": g[8], "vram_hits": g[10], "pcie_experts": g[11]}
            if "mean_miss_bytes" in out and g[7] > 0:
                row["pool_gbps"] = g[8] * LAYERS * out["mean_miss_bytes"] / (g[7] * 1e-3) / 1e9
            out["timing"][fx] = row
    return out


def main() -> int:
    runs = []
    for group in ("runs", "timing", "lowhit"):
        for d in sorted((HERE / group).glob("*")):
            r = run(d)
            if r:
                runs.append(r)
    if not runs:
        print("no runs", file=sys.stderr)
        return 1
    # the spread of decode across pcie_frac at default workers, per group/arm
    spread = {}
    for r in runs:
        if r["pool_workers"] != max(x["pool_workers"] for x in runs):
            continue
        arm = r["group"] + ":" + re.sub(r"-frac-.*|frac-.*", "", r["name"]).strip("-") if r["group"] == "lowhit" \
            else r["group"]
        for fx, v in r["tps"].items():
            spread.setdefault(arm, {}).setdefault(fx, []).append(v)
    spread_out = {arm: {fx: {"min": min(v), "max": max(v), "n": len(v),
                             "range_pct": (max(v) - min(v)) / statistics.mean(v) * 100}
                        for fx, v in fxs.items()} for arm, fxs in spread.items()}
    pcie_max = max((t["pcie_experts"] for r in runs for t in r.get("timing", {}).values()), default=None)
    summary = {"runs": runs, "frac_spread": spread_out, "pcie_experts_max": pcie_max}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for r in runs:
        tps = " ".join(f"{k}={v:.1f}" for k, v in r["tps"].items())
        extra = ""
        if "timing" in r:
            t = r["timing"]["struct"]
            extra = f"  struct: cpu {t['cpu_ms']:.2f} ms, wait {t['gpu_wait_ms']:.2f} ms, pcie {t['pcie_experts']:.2f}"
            if "pool_gbps" in t:
                extra += f", pool {t['pool_gbps']:.0f} GB/s"
        print(f"{r['group']:7} {r['name']:24} frac {r['pcie_frac']:.2f} w {r['pool_workers']:2} "
              f"slots {r['expert_slots']:5} {tps}{extra}")
    for arm, fxs in spread_out.items():
        print(arm, {fx: f"{v['min']:.1f}-{v['max']:.1f} ({v['range_pct']:.2f}%, n={v['n']})" for fx, v in fxs.items()})
    print("PCIe experts per layer-window, max over every timed run:", pcie_max)
    return 0


if __name__ == "__main__":
    sys.exit(main())
