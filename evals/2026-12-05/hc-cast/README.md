# hc_* cast: what the 8-bit hc copies cost against the GGUF's own rows (2026-12-05)

Question (roadmap task 4): the engine widens a pack's hyper-connection matrices to bf16 and reads them as hc8 copies
(int8, one f16 scale per 32 values of a row). Is that a second rounding of an already quantized matrix?

Method: `hccast.py BF16_GLOB TIER_GLOB` with `LLAMA_CPP` pointing at a llama.cpp checkout (for gguf-py), run from the
repo root. For every hc matrix it dequantizes the BF16 GGUF (reference) and the tier's GGUF, applies the converter's
bf16 widening and `tools/convert/hc8.py`'s quantizer, and reports relative Frobenius errors. Unsloth Qwen4-35B-A3B
UD v3.1 GGUFs (BF16, UD-Q6_K_XL, UD-Q8_K_XL). CPU only.

Results (`Q6_K_XL.txt`, `Q8_K_XL.txt`):

- **Q8_0 hc matrices (all of UD-Q6_K_XL's, most of UD-Q8_K_XL's down_inject): the hc8 copy is the GGUF matrix,
  value for value.** Q8_0 and hc8 share the group (32 values along a row). Spot check on three matrices: 0 differing
  values out of about 2.1 M each. The cast costs nothing on these tiers, so no KLD run is needed.
- **BF16 hc matrices (UD-Q8_K_XL: all 82 `hc_*_up`, 2 `down_inject`, the draft's `hc_head_*`): hc8 adds 0.68-0.81%
  relative error** that the pack does not have, the same error a Q8_0 tier carries. Serving UD-Q8_K_XL losslessly
  therefore needs a BF16 hc read at the A3B widths (`fused_gr` is BF16 but built for n_embd 2560 only). This belongs
  to E2 (UD-Q8_K_XL loading).
