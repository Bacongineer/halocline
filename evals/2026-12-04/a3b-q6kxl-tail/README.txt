date: 2026-12-04T15:06:47-07:00
A: /home/tcrypt/halocline/releases/99b7cc8c/bin/halocline-bench + /mnt/models/halocline/packs/Qwen4-35B-A3B-UD-IQ4_XS-v3.1-vision.halo
B: /home/tcrypt/halocline/releases/0fc23975/bin/halocline-bench + /mnt/models/halocline/packs/Qwen4-35B-A3B-UD-Q6_K_XL-v3.1-vision.halo
C: /home/tcrypt/halocline/releases/0fc23975/bin/halocline-bench + /mnt/models/halocline/packs/Qwen4-35B-A3B-UD-IQ4_XS-v3.1-vision.halo
engine args: --spec 8 --kv int8 --max-context 262144 --ple-io ram --expert-profile /home/tcrypt/wt/halocline-dm-a3b/evals/2026-12-04/a3b-q6kxl-tail/a3b-learned.prof
NVIDIA GeForce RTX 4090, 350.00 W, 615.78.08
packs on NVMe; NAS move on SATA may still run
               total        used        free      shared  buff/cache   available
Mem:              62           4           2           0          56          58
== run 1 arm A 2026-12-04T15:06:47-07:00
exit 0 run 1
== run 2 arm B 2026-12-04T15:08:01-07:00
exit 0 run 2
== run 3 arm B 2026-12-04T15:10:31-07:00
exit 0 run 3
== run 4 arm A 2026-12-04T15:11:55-07:00
exit 0 run 4
== run 5 arm C 2026-12-04T15:13:16-07:00
exit 0 run 5
== ABBA-DONE 2026-12-04T15:14:24-07:00

## Result (2026-12-04 ~15:15, RTX 4090 at 350 W)
| run | arm | conv | struct | prose | pp16384 (engine) | pp65536 (engine) | on card |
|---|---|--:|--:|--:|--:|--:|--:|
| 1 | A 99b7cc8c + IQ4_XS | 207.1 | 246.2 | 197.5 | 10,818 | 12,166 | 18.5 GiB |
| 2 | B 0fc23975 + Q6_K_XL | 177.2 | 206.3 | 161.7 | 10,647 | 11,388 | 21.8 GiB |
| 3 | B 0fc23975 + Q6_K_XL | 177.2 | 207.6 | 161.4 | 10,669 | 11,392 | 21.8 GiB |
| 4 | A 99b7cc8c + IQ4_XS | 208.6 | 246.5 | 198.3 | 11,550 | 12,140 | 18.5 GiB |
| 5 | C 0fc23975 + IQ4_XS | 208.6 | 246.5 | 198.1 | 11,532 | 12,151 | 18.5 GiB |

- C equals A within 0.1%: the branch is neutral for the IQ4_XS pack (every expert resident, the tail stays off).
- Q6_K_XL now starts (99b7cc8c refuses it: "Q6_K experts have fast kernels only for the covered pairs and shapes")
  and runs at -15/-16/-18% decode against IQ4_XS, same draft acceptance (struct 84.7 vs 84.6%), so the cost is
  expert bytes (2.6 MB a Q6_K_XL expert). Unsloth's mean KLD: 0.0247 against 0.0532 (-54%).
- Served from 2026-12-04 15:15 as the 262K console entry. Live smoke through the Berth gateway: text 165.9 tok/s,
  44/60 drafts; vision (1,023 prompt tokens) 2,759 t/s prefill, 186.3 tok/s decode, 111/146 drafts.
