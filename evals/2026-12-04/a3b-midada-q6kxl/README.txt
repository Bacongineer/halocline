date: 2026-12-04T16:50:32-07:00
A: /home/tcrypt/halocline/releases/0fc23975/bin/halocline-bench + Q6_K_XL
B: /home/tcrypt/halocline/releases/5ac1e003/bin/halocline-bench + Q6_K_XL (sm_89 mid chain at n_embd 2048)
KLD base: /data/models/halocline/kld-bases/qwen4-35b-a3b-bf16-base.kld (sha256 ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641, PPL 7.5364)
engine args: --spec 8 --kv int8 --max-context 262144 --ple-io ram --expert-profile /home/tcrypt/wt/halocline-dm-a3b/evals/2026-12-04/a3b-midada-q6kxl/a3b-learned.prof
NVIDIA GeForce RTX 4090, 350.00 W, 615.78.08
== run 1 arm A 2026-12-04T16:50:32-07:00
exit 0 run 1
== run 2 arm B 2026-12-04T16:51:56-07:00
exit 0 run 2
== run 3 arm B 2026-12-04T16:53:20-07:00
exit 0 run 3
== run 4 arm A 2026-12-04T16:54:42-07:00
exit 0 run 4
== quality 100 Q6 2026-12-04T16:56:05-07:00
exit 0 quality Q6
== DONE 2026-12-04T16:59:14-07:00

## Result (2026-12-04, RTX 4090 at 350 W)
run1-A: conv 176.5 tok/s; struct 207.4 tok/s; prose 163.8 tok/s; pp16384 10562 t/s engine; pp65536 11374 t/s engine; 
run2-B: conv 178.0 tok/s; struct 209.0 tok/s; prose 165.0 tok/s; pp16384 10722 t/s engine; pp65536 11389 t/s engine; 
run3-B: conv 178.1 tok/s; struct 210.1 tok/s; prose 164.2 tok/s; pp16384 10714 t/s engine; pp65536 11378 t/s engine; 
run4-A: conv 177.2 tok/s; struct 207.7 tok/s; prose 164.2 tok/s; pp16384 10730 t/s engine; pp65536 11377 t/s engine; 
quality-Q6: KLD mean 0.02690  median 0.00907  p99 0.2899  max 2.4873 | same top-1 93.33%    | PPL 7.5236 +/- 0.1268   base PPL 7.5257   ln(PPL/base) -0.00
