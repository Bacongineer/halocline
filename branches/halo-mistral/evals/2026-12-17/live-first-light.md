# 2026-12-17 live first light — Mistral 5 Nano 95B-A7B-Preview

Host: aphotic, RTX 4090 24 GB, context 8192, one-row windows, no MTP, text only.
Pack: `/mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo` (55.879 GiB).
Engine weights: 9.46 GiB BF16 + 12.90 GiB expert cache (4144 slots, 148 per layer); 725 MiB VRAM free.

Raw engine lines (from `~/.cache/halo/<model>/engine.log`):

    halo serve: prompt 25 tokens = 0 reused + 25 read in 1138 ms (22.0 tok/s), 41 generated in 1914 ms (21.4 tok/s), drafts accepted 0 of 0, 1 checkpoints
    halo serve: decode expert cache hit rate: 83.1% (9540 hits / 11480 lookups)
    halo serve: prompt 66 tokens = 65 reused + 1 read in 0 ms (285469.6 tok/s), 4 generated in 114 ms (35.2 tok/s), drafts accepted 0 of 0, 1 checkpoints
    halo serve: decode expert cache hit rate: 91.0% (1019 hits / 1120 lookups)

HTTP totals for the same request ("What is the capital of Italy? Answer briefly.", max_tokens 64, temperature 0):
3.17 s elapsed, `prompt_per_second` 22.0, `predicted_per_second` 22.2, content "Rome.".

Warm repeat of the Germany prompt: 41 generated in 1026 ms (39.9 tok/s), 88.9% expert cache hit.

Multi-turn 2+2 then 3+3: 35 prompt tokens in 1680 ms (20.8 tok/s), 43 generated in 1824 ms (23.6 tok/s), answer "6".

Tailnet request over `https://aphotic.tail2a8bb.ts.net:8100/v1`: "What is 7*8?" 3.2 s wall, 20.9 tok/s, answer "56".

Greedy output for the France prompt was token-identical before and after adding the VRAM expert cache:
`[34, 1073, 2731, 14852, 1376, 3236, 9031, 147699, 5830, 9056, 1398, 10188, 77022, 1046, 1408, 9420]`
(`[THINK]I need respond to user simple factual question capital of France briefly. I'll ...`).

Not run: MTP speculation, FP8 KV/indexer, long-context needles, vision, quality/KLD gate.
