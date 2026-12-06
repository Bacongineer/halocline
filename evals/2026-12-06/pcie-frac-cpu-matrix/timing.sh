#!/bin/bash
# The same bench with --decode-timing (a diagnostic flag, off by default): the per-request line gives, per
# layer-window, the CPU experts, VRAM hits and PCIe experts, and the window time split. Run from the repo root.
set -u
PACK=${PACK:?set PACK to the QFN-UD-IQ4_XS .halo pack}
OUT=evals/2026-12-06/pcie-frac-cpu-matrix
BENCH=${BENCH:-build/bin/halocline-bench}
run() { local name=$1 frac=$2; shift 2; mkdir -p $OUT/timing/$name
  if [ "$frac" = auto ]; then unset HALO_SCRATCH_PCIE_FRAC; else export HALO_SCRATCH_PCIE_FRAC=$frac; fi
  $BENCH --model "$PACK" -t conv,struct,prose --seed 1 -o json --logs $OUT/timing/$name -- --kv int8 --decode-timing "$@" \
    > $OUT/timing/$name/bench.json 2> $OUT/timing/$name/bench.err; echo "$name exit=$?"; }
for f in 0.00 0.55 1.00; do run frac-$f $f; done
for w in 4 8 15; do run workers-$w-frac-0.55 0.55 --pool-workers $w; run workers-$w-frac-1.00 1.00 --pool-workers $w; done
