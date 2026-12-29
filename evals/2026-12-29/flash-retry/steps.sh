set -eu
python3 -B evals/2026-12-29/flash-retry/flash.py "$PWD" build/bin/halocline "$1" data/profiles/qwen4exp-48x512.prof "$2"
