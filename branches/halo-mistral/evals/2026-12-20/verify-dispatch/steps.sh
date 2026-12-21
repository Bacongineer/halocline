#!/bin/sh
# Run from the repository root. Run the gpu step only inside an exclusive Ada lease.
set -eu
build=${2:?supply the build directory}
case $1 in
    build)
        cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON
        cmake --build "$build" --parallel 10
        exit 0
        ;;
    host)
        ctest --test-dir "$build" -L '^cpu$' -R '^mistral5' --no-tests=error -j1 \
            --output-on-failure --output-junit verify-host.xml
        ;;
    gpu)
        ctest --test-dir "$build" -L '^gpu$' -R '^mistral5_(grouped_moe_parity_gpu|prefill_parity)_test$' \
            --no-tests=error -j1 --output-on-failure --output-junit verify-gpu.xml
        ;;
    *) echo 'Usage: sh steps.sh build|host|gpu BUILD_DIR' >&2; exit 2 ;;
esac
python3 - "$build/verify-$1.xml" "$1" <<'PY'
import sys
import xml.etree.ElementTree as ET

suffixes = {
    'host': ['fp8_cache', 'draft_vocab', 'verify_state', 'expert_group', 'grouped_moe_parity', 'topk_key'],
    'gpu': ['prefill_parity', 'grouped_moe_parity_gpu'],
}
expected = sorted('mistral5_' + name + '_test' for name in suffixes[sys.argv[2]])
cases = list(ET.parse(sys.argv[1]).iter('testcase'))
if sorted(case.attrib['name'] for case in cases) != expected:
    sys.exit('Unexpected CTest selection')
for case in cases:
    if case.get('status') != 'run' or any(case.find(k) is not None for k in ('failure', 'error', 'skipped')):
        sys.exit('Did not pass: ' + case.attrib['name'])
print('Passed:', ', '.join(expected))
PY
