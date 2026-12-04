date: 2026-12-04T16:36:05-07:00
A: /home/tcrypt/halocline/releases/0fc23975/bin/halocline-bench + Q6_K_XL
B: /home/tcrypt/halocline/releases/42aa54a8/bin/halocline-bench + Q6_K_XL (GDN fused at n_embd 2048)
KLD base: /data/models/halocline/kld-bases/qwen4-35b-a3b-bf16-base.kld (sha256 ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641, PPL 7.5364)
engine args: --spec 8 --kv int8 --max-context 262144 --ple-io ram --expert-profile /home/tcrypt/wt/halocline-dm-a3b/evals/2026-12-04/a3b-gdn-a3b-and-kld/a3b-learned.prof
NVIDIA GeForce RTX 4090, 350.00 W, 615.78.08
== run 1 arm A 2026-12-04T16:36:05-07:00
exit 0 run 1
== run 2 arm B 2026-12-04T16:37:28-07:00
exit 0 run 2
== run 3 arm B 2026-12-04T16:38:50-07:00
exit 0 run 3
== run 4 arm A 2026-12-04T16:40:13-07:00
exit 0 run 4
== quality 100 Q6 2026-12-04T16:41:35-07:00
exit 0 quality Q6
== quality 100 IQ4 2026-12-04T16:44:45-07:00
exit 0 quality IQ4
== DONE 2026-12-04T16:47:21-07:00

## Result (2026-12-04, RTX 4090 at 350 W)
run1-A: conv 177.3 tok/s; struct 207.4 tok/s; prose 164.2 tok/s; pp16384 10727 t/s engine; pp65536 11397 t/s engine; 
run2-B: conv 177.3 tok/s; struct 206.5 tok/s; prose 161.9 tok/s; pp16384 10735 t/s engine; pp65536 11383 t/s engine; 
run3-B: conv 177.2 tok/s; struct 207.5 tok/s; prose 164.1 tok/s; pp16384 10737 t/s engine; pp65536 11383 t/s engine; 
run4-A: conv 177.1 tok/s; struct 206.6 tok/s; prose 162.0 tok/s; pp16384 10728 t/s engine; pp65536 11373 t/s engine; 
quality-IQ4: KLD mean 0.06587  median 0.02309  p99 0.7574  max 6.3318 | same top-1 89.72%    | PPL 7.6005 +/- 0.1286   base PPL 7.5257   ln(PPL/base) 0.009
quality-Q6: KLD mean 0.02690  median 0.00907  p99 0.2899  max 2.4873 | same top-1 93.33%    | PPL 7.5236 +/- 0.1268   base PPL 7.5257   ln(PPL/base) -0.00
