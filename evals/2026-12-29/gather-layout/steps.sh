set -eu
for mode in nvfp4 mixed kquant q2 fused_iq; do
    build/prefill_layout_test "$mode"
done
