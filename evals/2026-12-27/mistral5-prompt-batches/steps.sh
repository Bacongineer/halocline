#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root in a Python environment with the test dependencies.
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DBUILD_TESTING=ON -DWERROR=ON -DPython3_EXECUTABLE="$(command -v python3)"
ninja -C build -j5
sha256sum build/bin/halocline build/bin/halocline-bench
python3 -m unittest -v \
    serve.tests.test_process_lines.PumpLines.test_prompt_progress_belongs_to_its_slot \
    serve.tests.test_process_lines.BatchSlotLines.test_batch_prompt_time_and_reuse_are_not_decode \
    serve.tests.test_parallel.ParallelService.test_cold_prompts_share_the_read_phase_and_report_independent_progress
build/prompt_match_test
PYTHON="$(command -v python3)" HALO_BIN="$PWD/build/bin/halocline" \
    HALO_BENCH_BIN="$PWD/build/bin/halocline-bench" tools/verify.sh build
