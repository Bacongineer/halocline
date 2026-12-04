#!/bin/sh
# One KV type at one context: restart the server, wait for the model, run one logprob capture.
#   ./kv_run.sh fp16 65536 3 fp16-48k
# env: REL (the release dir), PACK, PORT, TOKENS
set -eu
kv="$1"; ctx="$2"; depth="$3"; out="$4"
REL=${REL:-/home/tcrypt/halocline/releases/99b7cc8c}
PACK=${PACK:-/data/models/halocline/packs/Qwen4-35B-A3B-UD-IQ4_XS-v3.1-vision.halo}
PORT=${PORT:-8200}
TOKENS=${TOKENS:-64}
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=/tmp/opencode/serve-$kv-$ctx.log

pkill -f "port $PORT" 2>/dev/null || true
sleep 3
cd "$REL"
nohup ./bin/halocline serve "$PACK" --python /home/tcrypt/halocline/releases/b22ecbb2/.venv/bin/python \
  --host 127.0.0.1 --port "$PORT" --alias kvtest --spec 8 --prefill auto --max-context "$ctx" \
  --kv "$kv" --vision cpu --expert-profile /home/tcrypt/wt/halocline-qwen4-35b/data/profiles/qwen4exp-40x256.prof \
  --ram-reserve-mib 2048 > "$LOG" 2>&1 &
for i in $(seq 1 60); do
  h=$(curl -s --max-time 3 "http://127.0.0.1:$PORT/health" || true)
  case "$h" in *'"loaded": true'*) break;; esac
  sleep 5
done
grep -E "expert cache|experts live|kv +[0-9]" "$LOG" | tail -3 || true
python3 "$HERE/${PROBE:-kv_probe.py}" run --url "http://127.0.0.1:$PORT" --label "$kv" --depth "$depth" \
  --out "$HERE/$out.json"
grep -E "s1 done" "$LOG" | tail -1 || true
