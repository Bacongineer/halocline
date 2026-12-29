#!/usr/bin/env bash
set -euo pipefail
# Run from the PR root on an idle card. Use absolute paths.
old=$1 pack=$2 profile=$3 dense=$4 out=$5
here=$PWD/evals/2026-12-29/nemochonk-review
merged=$PWD/build/bin/halocline
mkdir "$out"
python3 -B "$here/no-device.py" build "$out/hidden"
python3 -B "$here/answers.py" check "$pack"
for mode in ref solo batch; do
    exe=$merged
    if [[ $mode == ref ]]; then exe=$old; fi
    taskset -c 2-7,10-15 python3 -B "$here/answers.py" run "$exe" "$pack" "$profile" "$out/answers-$mode" "$mode"
    xz -k "$out/answers-$mode/results.json"
done
python3 -B "$here/compare.py" "$out"
taskset -c 2-7,10-15 python3 -B "$here/slot_progress.py" "$merged" "$pack" "$profile" "$out/concurrent"
HALO_MISTRAL5_PACK=$pack HALO_QWEN35_PACK=$dense taskset -c 2-7,10-15 ctest --test-dir build -L gpu -j 1 \
    --no-tests=error --output-on-failure --output-junit "$out/tests.xml"
