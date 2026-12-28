#!/bin/sh
# Run on an idle Ada GPU. Supply two native binaries, the IQ3_S pack and a fixed expert profile.
set -eu
[ "$#" = 4 ] || { echo 'usage: sh steps.sh BASE NEW PACK PROFILE' >&2; exit 2; }
dir=$(dirname "$0")
sha256sum "$1" "$2" "$4"
nvidia-smi --query-gpu=name,power.limit --format=csv
for arm in A1 B1 B2 A2; do
    case $arm in A*) exe=$1 ;; B*) exe=$2 ;; esac
    echo "$arm $(cat /proc/loadavg)"
    python3 "$dir/probe.py" "$exe" "$3" "$4" >"$arm.json" 2>"$arm.log"
done
python3 "$dir/report.py" A1.json B1.json B2.json A2.json
