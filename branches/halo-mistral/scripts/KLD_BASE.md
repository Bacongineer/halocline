# Mistral 5 Nano self-reference KLD base: pipeline and exact layout (2026-12-17)

The control build is `/home/tcrypt/halocline/releases/halo-mistral-538cc49/bin/halocline`, sha256
`8e65cc0410da0ece9815d5eeeb35db7cc7e0e3755e4b5517bd2ca358f787070a`. It is the frozen 46cb91a-lineage
BF16-trunk + MXFP4-expert build (`--spec 0`, BF16 KV, BF16 indexer). No true BF16 model exists for this
architecture (the checkpoint stores routed experts only as MXFP4 codes; llama.cpp has no Mistral 5 support), so this
base measures every later quantization arm against our own stored-precision control.

## Inputs already staged on aphotic

`/mnt/models/halocline/kld-bases/mistral5/` holds the 100 wikitext-2 test chunks:
- `chunks.json`: `n_ctx=512`, `n_chunk=100`, `first=256`, `bos=[1]`, wiki sha256
  `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`, `chunk0_head [1,2722,1354,23387,4526,35989,1354,183097]`.
- `chunk-000.ids` .. `chunk-099.ids`: 512 comma-separated token ids each.

## Scripts

- `generate_kld_base.py` (resume-capable) runs the control binary once per missing chunk and builds/checks the base.
  Defaults target `raw-100/` under `/mnt/models/halocline/kld-bases/mistral5/` and
  `mistral5-bf16-trunk-base.kld`. It checks the engine sha256, validates all chunk files, skips any raw chunk whose
  size is already exactly `512 * 262144 * 4 = 536,870,912` bytes, writes each new chunk to `.part` then atomically
  renames it, appends exact commands/stdout/stderr to `raw-100/chunk-XXX.log`, preserves wrong-size raw files as
  `.bad-<time>`, retries failures, and writes `raw-100/manifest.json` with timings and hashes. After all chunks exist
  it converts with `kld_from_logits.py` and runs `tools/depth_kld/depth_kld.py check`.
- `kld_from_logits.py` builds the stock `_logits_` base from `raw-100/chunk-XXX.f32` using the exact llama.cpp
  `log_softmax` quantization (`tools/perplexity/perplexity.cpp`): fp32 max/min, min clamped to max-16, double sum of
  `expf`, `log_sum_exp` float, `scale=(max-min)/65535`, `min_log_prob=min-max-log_sum_exp`, `nearest_int` add-const
  trick `(bits & 0x7fffff) - 0x400000`, and zero rows when `scale == 0`.
- `test_kld_base.py`: CPU tests for `quant_row` against a scalar llama.cpp transcription, odd-vocab padding,
  end-to-end small base + `depth_kld.py check`, and the generator's resume/dry-run/wrong-size/sha refusal paths.

Not run yet (no GPU work in this turn). Exact command for the GPU window:

```sh
python3 branches/halo-mistral/scripts/generate_kld_base.py \
  --engine /home/tcrypt/halocline/releases/halo-mistral-538cc49/bin/halocline \
  --model /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo \
  --chunks-dir /mnt/models/halocline/kld-bases/mistral5 \
  --raw-dir /mnt/models/halocline/kld-bases/mistral5/raw-100 \
  --base-out /mnt/models/halocline/kld-bases/mistral5/mistral5-bf16-trunk-base.kld
```

Per chunk the script effectively runs (the engine binary takes flags directly; its help line writes `halocline
generate` but argv parsing expects `--model` as the first flag, verified on the control and integrated binaries):

```sh
ENGINE --model PACK --tokens-file chunk-XXX.ids --max-new 1 --max-context 1024 \
  --diag-serial-prompt --diag-logits raw-100/chunk-XXX.f32.part --gpu 0
```

`--diag-serial-prompt` runs one `decode_window` per prompt token (511 rows) and then the final decode (1 row) writes
512 fp32 rows of 262,144 logits = 536,870,912 bytes. Rows 256..510 (255 rows) are scored; rows 0..255 and 511 are
stored/ignored respectively.

## Exact base header and size

Stock base (`_logits_`), n_ctx 512, n_vocab 262,144, n_chunk 100, first 256:

| Part | Bytes |
|---|---:|
| magic `_logits_` | 8 |
| `u32 n_ctx` = 512 | 4 |
| `i32 n_vocab` = 262144 | 4 |
| `i32 n_chunk` = 100 | 4 |
| token ids `int32[100][512]` | 204,800 |
| scored rows `100 * 255` | 25,500 rows |
| one row: `f32 scale`, `f32 min_log_prob`, `u16[262144]` (even; no pad) | 524,296 |
| **total** | **13,369,752,820** (12.452 GiB) |

`row_u16 = 2*((n_vocab + 1)//2) + 4 = 262,148` uint16 = 524,296 bytes; a 20-chunk prefix is
`20 + 4*512*20 + 20*255*524296 = 2,673,950,580` bytes.

`python3 tools/depth_kld/depth_kld.py check BASE` expectations for this file: magic `_logits_` (stock, not
`_logitsF`), `n_ctx=512`, `n_vocab=262144`, `n_chunk=100`, derived `first = n_ctx//2 = 256`, `window = n_ctx-1-first =
255` rows per chunk, size exactly `20 + 4*512*100 + 100*255*524296 = 13,369,752,820` bytes; exit 0 and prints
`ok   BASE: stock base, n_ctx 512, scored from 256 (255 rows per chunk), 100 chunks, n_vocab 262144, 13369752820 bytes`.
The engine gate (`include/halo/program/ppl_gate.hpp`) reads the same 20-byte stock header (depth bases use 24 bytes
with `first` after `n_chunk`), `row_u16_ = 2*((n_vocab+1)/2)+4`, and expects chunk prompts of `first + 1 = 257` tokens.
