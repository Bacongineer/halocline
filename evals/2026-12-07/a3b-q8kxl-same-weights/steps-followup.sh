#!/bin/bash
# Follow-up to kld-validate-1207 (Halocline #42), operator 2026-12-07: separate the two causes in the L3 floor.
#   Z  llama.cpp Q8 batched, the L2 flags, vs its own base QB: the zero control (expected ~0: base encoding only)
#   N  llama.cpp Q8 batched with --no-op-offload vs QB: the CPU-held experts stay on the CPU, as they do at -ub 1.
#      N ~ L3 (0.0179): the floor is CPU-vs-GPU expert arithmetic.  N ~ Z: the floor is batched-vs-decode.
# Both on the first 20 chunks, the same positions as L3.  Runs inside Berth b256 (until 11:00).
set -u
D=.; cd $D
export PATH=$HOME/.local/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin
G=Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
QB=qwen4-35b-a3b-ud-q8kxl-llamacpp-fb8774a79-base.kld
LP=llama.cpp-fb8774a79/build/bin/llama-perplexity
END=$(date -d '10:55' +%s)
log() { echo "== $(date '+%F %T') $*"; }
fits() { [ $(( END - $(date +%s) )) -ge $1 ] || { log "SKIP $2: needs $1 s"; return 1; }; }
sha256sum -c qbase.sha256 || { log "QB changed"; exit 2; }
(while sleep 10; do echo "$(date +%T) $(free -m | awk '/Mem:/{print "used",$3,"avail",$7}') vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; done) > mem.log & MP=$!
lp() { local tag=$1 to=$2; shift 2; log "llama $tag"
  timeout $to $LP -m "$G" -ngl 99 -fa on -ot per_layer_token_embd=CPU --n-cpu-moe 26 -c 512 -t 16 "$@" > llama-$tag.txt 2>&1
  echo "$tag rc=$?"; }
fits 400 Z && lp Z 600 -b 8192 --chunks 20 --kl-divergence-base $QB --kl-divergence
fits 900 N && lp N 1800 -b 8192 --chunks 20 --kl-divergence-base $QB --kl-divergence --no-op-offload
kill $MP
for f in llama-Z.txt llama-N.txt; do echo "$f"; grep -E "Mean    KLD|Same top p|Median  KLD|Maximum KLD|computing over" $f | sort -u; done > summary.txt
ml() { awk '{print $5}' mem.log | sort -n | head -1; }; echo "RAM avail min MiB $(ml)" >> summary.txt
cat summary.txt; log done
