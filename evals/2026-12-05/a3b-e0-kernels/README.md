# Qwen4-35B-A3B on the sm_89 hot paths: the E0 kernels, one at a time, 2026-12-05

The fused decode kernels were written for Flash-Next's shape (n_embd 2560, hyper-connection rank 320, head width 2560).
E0 templates them on the shape so the A3B (2048, 256, 2048) takes them too. Each arm below adds one change to the same
engine and runs the same pack and flags, so each step's gain belongs to that kernel.

RTX 4090 at 350 W, pack `Qwen4-35B-A3B-UD-Q6_K_XL-v3.1-vision.halo`, `--spec 8 --kv int8 --max-context 262144
--ple-io ram`, a learned expert profile, the bench fixtures conv, struct and prose at seed 1. The bench JSON's `commit`
field is the build tree's configure stamp, not the branch head.

## Arms

| arm | branch | what it adds | conv | struct | prose | file |
|---|---|---|---|---|---|---|
| main | e0-draft-prefetch (main's decode) | nothing: the A3B on the generic hyper-connection read and head | 176.0 | 212.4 | 161.5 | bench-main.json, bench-main-2.json |
| hc read | e0-hc-read-a3b | the fused hyper-connection read (`hc_read_ada`) at n_embd 2048, rank 256 | 186.3 | 232.2 | 179.0 | bench-hc-read.json |
| heads | e0-head-a3b | the Q8_0 bit-plane verify head and the 2-bit draft proxy at width 2048, with `--draft-vocab` n32768 | 203.4 | 249.6 | 195.8 | bench-heads-draft-vocab.json |
| all | a3b-integ | both, merged | 223.2 | 273.3 | 205.2 | bench-all.json, bench-all-2.json |

The A3B pack carries no draft vocabulary, so before `--draft-vocab` reached qwen4exp the drafter scored all 248,320
rows of the head on every draft step. The heads arm and the merged arm pass the vocabulary; main and the hc read arm do
not.

## Verify window time by token count

Every bench result carries `verify_ms_by_t`: the mean time of one verify window of T tokens. Main: 6.73 / 8.60 / 10.32
ms at T = 1 / 2 / 3; hc read 6.20 / 7.85 / 9.37; all 6.14 / 7.70 / 9.28.

## Parity

| test | shape | result | file |
|---|---|---|---|
| `hc_read_ada_parity 3` | n_embd 2560, rank 320 | bitwise | parity-hc_read_ada_parity_3.txt |
| `hc_read_ada_parity 3 --a3b` | n_embd 2048, rank 256 | bitwise | parity-hc_read_ada_parity_3_--a3b.txt |
| `q80_vhead_parity 248320 3` | head width 2560 | OK | parity-q80_vhead_parity_248320_3.txt |
| `q80_vhead_parity 248320 3 --a3b` | head width 2048 | OK | parity-q80_vhead_parity_248320_3_--a3b.txt |
| `q80_proxy_parity 100000 200` | head width 2560 | OK | parity-q80_proxy_parity_100000_200.txt |
| `q80_proxy_parity 100000 200 --a3b` | head width 2048 | OK | parity-q80_proxy_parity_100000_200_--a3b.txt |
| `hc8_up_b16_parity` | both widths | pass | parity-hc8_up_b16_parity.txt |

`hc_read_ada_parity` compares the fused read with the three kernels it replaces, T = 1 to 8, three times each: 0
differing bytes. The hc read runs 128 CTAs of 512 threads, one CTA per SM, with 51,200 bytes of shared memory up to
T = 6. Flash-Next's SASS is identical apart from three `__LINE__` immediates (hc read) and byte-identical (heads).
