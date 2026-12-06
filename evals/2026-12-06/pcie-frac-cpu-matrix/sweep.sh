#!/bin/bash
# Decode speed against pcie_frac and --pool-workers on the reference machine (i9-14900K, RTX 4090 at 350 W).
# pcie_frac has no flag; this run used a local build with a scratch HALO_SCRATCH_PCIE_FRAC override in
# qfn_run.cpp (scratch.patch here, not part of the PR). Run from the repository root under a Berth lease.
set -u
PACK=${PACK:?set PACK to the QFN-UD-IQ4_XS .halo pack}
OUT=evals/2026-12-06/pcie-frac-cpu-matrix
BENCH=${BENCH:-build/bin/halocline-bench}
run() {  # name, env frac (or "auto"), extra engine args...
  local name=$1 frac=$2; shift 2
  mkdir -p $OUT/runs/$name
  if [ "$frac" = auto ]; then unset HALO_SCRATCH_PCIE_FRAC; else export HALO_SCRATCH_PCIE_FRAC=$frac; fi
  $BENCH --model "$PACK" -t conv,struct,prose --seed 1 -o json --logs $OUT/runs/$name -- --kv int8 "$@" \
    > $OUT/runs/$name/bench.json 2> $OUT/runs/$name/bench.err
  echo "$name exit=$? $(date +%T)"
}
nvidia-smi --query-gpu=name,power.limit,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader > $OUT/gpu.txt
for rep in a b; do
  for f in auto 0.00 0.19 0.37 0.55 0.75 1.00; do run frac-$f-$rep $f; done
done
for w in 8 12 16 20 23; do run workers-$w auto --pool-workers $w; done
run affinity-pcores auto --pool-affinity p-cores
run affinity-all auto --pool-affinity all
