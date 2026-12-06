#!/bin/bash
# pcie_frac and --pool-workers where fewer experts fit in VRAM: the served context (262144) and two smaller expert
# caches (3000 and 1500 slots against the 4090's auto 7531), a stand-in for a card with less VRAM (the hit rate
# falls; the card's own bandwidth does not). --decode-timing on every run. Run from the repo root.
set -u
PACK=${PACK:?set PACK to the QFN-UD-IQ4_XS .halo pack}
OUT=evals/2026-12-06/pcie-frac-cpu-matrix
BENCH=${BENCH:-build/bin/halocline-bench}
run() { local name=$1 frac=$2; shift 2; mkdir -p $OUT/lowhit/$name
  if [ "$frac" = auto ]; then unset HALO_SCRATCH_PCIE_FRAC; else export HALO_SCRATCH_PCIE_FRAC=$frac; fi
  $BENCH --model "$PACK" -t conv,struct,prose --seed 1 -o json --logs $OUT/lowhit/$name -- --kv int8 --decode-timing "$@" \
    > $OUT/lowhit/$name/bench.json 2> $OUT/lowhit/$name/bench.err; echo "$name exit=$?"; }
for arm in "ctx262k:--max-context 262144" "cache3000:--expert-cache 3000" "cache1500:--expert-cache 1500"; do
  tag=${arm%%:*}; args=${arm#*:}
  for f in 0.00 0.19 0.55 1.00; do run $tag-frac-$f $f $args; done
  run $tag-w8-frac-0.55 0.55 $args --pool-workers 8
  run $tag-w8-frac-1.00 1.00 $args --pool-workers 8
done
