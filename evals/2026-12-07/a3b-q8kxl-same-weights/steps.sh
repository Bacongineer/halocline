#!/bin/bash
# KLD validation (booked Mon 2026-12-07 08:45-11:00, after the research run b205). Operator 2026-12-06: validate the
# KLD gate and the llama.cpp comparison against a same-weights reference (Halocline issue: same-weights gate).
# Arms, all on Unsloth Qwen4-35B-A3B-GGUF UD-Q8_K_XL @ 85a51187, wikitext-2 512-token chunks:
#   L1 llama.cpp Q8 vs the BF16 base (completes the engine-vs-engine table at Q8)
#   L2 llama.cpp Q8 writes its own logits as a base (the same-weights reference)
#   L3 llama.cpp Q8 one token per ubatch vs L2 (llama.cpp's own batched-vs-decode path floor)
#   H1/H2 Halocline Q8 pack (int8 / fp16 KV) vs L2: the engine gap with no quantization in it
set -u
D=.; cd $D
export PATH=$HOME/.local/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin
R=releases/a3b-integ-3b6f8c0b                       # the served A3B engine
Q8=Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo
G=Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
KB=qwen4-35b-a3b-bf16-base.kld
QB=qwen4-35b-a3b-ud-q8kxl-llamacpp-fb8774a79-base.kld
LP=llama.cpp-fb8774a79/build/bin/llama-perplexity            # fb8774a79, the build of the Q6 comparison
END=$(date -d '10:55' +%s)
log() { echo "== $(date '+%F %T') $*"; }
fits() { [ $(( END - $(date +%s) )) -ge $1 ] || { log "SKIP $2: needs $1 s"; return 1; }; }
(while sleep 10; do echo "$(date +%T) $(free -m | awk '/Mem:/{print "used",$3,"avail",$7}') vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; done) > mem.log & MP=$!
[ -f "$G" ] || { log "missing $G"; kill $MP; exit 2; }
# llama.cpp: the Q6 run's flags, more experts on the CPU for Q8 (62 GB); retry with more if it does not fit
lp() { local tag=$1 to=$2; shift 2; local rc=1
  for moe in 26 32; do log "llama $tag n-cpu-moe $moe"
    timeout $to $LP -m "$G" -ngl 99 -fa on -ot per_layer_token_embd=CPU --n-cpu-moe $moe -c 512 -t 16 "$@" > llama-$tag.txt 2>&1
    rc=$?; echo "$tag rc=$rc"; [ $rc -eq 0 ] && break; done; return $rc; }
fits 1500 L1 && lp L1 1800 -b 8192 --kl-divergence-base $KB --kl-divergence
[ -s "$QB" ] || { fits 1500 L2 && lp L2 1800 -b 8192 -f wiki.test.raw --chunks 100 --kl-divergence-base $QB; }
[ -s "$QB" ] && sha256sum $QB > qbase.sha256
eng=(--spec 8 --max-context 262144 --ple-io ram --ram-reserve-mib 2048)
bench() { local tag=$1; shift; log "bench $tag"; mkdir -p logs-$tag
  timeout 2400 $R/bin/halocline-bench --engine $R/bin/halocline --logs logs-$tag --model $Q8 -o json --quality 100 \
    --kld-base $QB -- "${eng[@]}" "$@" > bench-$tag.json 2> bench-$tag.err; echo "$tag rc=$?"; }
if [ -s "$QB" ]; then
  fits 900 H1 && bench H1-int8 --kv int8
  fits 900 H2 && bench H2-fp16 --kv fp16
  fits 1200 L3 && lp L3 2400 -b 512 -ub 1 --chunks 20 --kl-divergence-base $QB --kl-divergence
fi
kill $MP
python3 $D/summary.py > summary.txt 2>&1; cat summary.txt; log done
