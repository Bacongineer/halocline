# reset-text with MTP active

The fresh process ran B alone. The other ran A, B, C, B. Both B replies matched the fresh reply.
A rejected proposals. Every request read its full prompt. The pack lacks vision/mmproj.
See [the separate image and timing checks](../reset-image/). This test makes no speed claim.

Release sm_89, RTX 4090, driver 620.85.02, 450 W. Mistral-5-Nano-MXFP4-mtp.halo, BF16 KV.
Each engine had 124 expert slots per layer. `halocline.service` stayed inactive during these Berth checks.
Last service activation: 2026-12-18 20:59:43 EST. NRestarts=0. These are correctness runs, not ABBA timings.

Set `PACK` to the model path. Build from the checkout root. Use an isolated GPU for the checks.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5 -DBUILD_TESTING=ON
ninja -C build bin/halocline mistral5_reset_extents_gpu_test
build/mistral5_reset_extents_gpu_test
build/bin/halocline --model "$PACK" --serve --max-context 8192 --expert-cache 500 --spec 4
```

Use the comma-separated IDs in `data/bench`. A is `struct.ids`. B omits the first three IDs of `conv.ids`.
C omits the first four IDs of `prose.ids`. Send `GEN LIMIT temperature=0 seed=43 IDS` after `READY`.
Wait for each `DONE` before the next request. Send `QUIT` after the last reply.
Use A64, B48, C16, B48 for the switch process and B48 for the fresh control.
The digit suffix sets LIMIT. Compare all `T` lines including newlines. The `T` hashes below cover only those lines. All hashes use SHA256.
The two draft counts after `length` are accepted and offered. The next field counts reused tokens.

Use `fresh` or `switch` for `CASE`. Run the commands below from the checkout root. Use a fresh engine for each case.
Send the printed lines one at a time as described above. Do not pipe all requests at once.
Save the complete stdout and stderr streams as `OUT` and `ERR`. The second command checks these files.

```sh
python3 branches/halo-mistral/evals/2026-12-19/reset-text/steps.py CASE
python3 branches/halo-mistral/evals/2026-12-19/reset-text/steps.py CASE OUT ERR
```

```text
candidate 7b43f85726dedf628cfbbb256bc320176ecb005a
bin/halocline 1d27bf00925837305f6b1ee5cc20fa38ed641cbacde257d481fa4b708cc42507
mistral5_reset_extents_gpu_test 36badb95239e1b32c4b35cf87c1fd87dd82fe41ad979b59c02d522da15dc1cd7
load averages at fresh and switch: 0.95 4.42 4.74 / 0.96 4.31 4.70
fresh
DONE 48 35 1343.3 911.0 length 32 33 0 13882 15010 0 0 0.0 35 0
T 5deda48bc98c4a8ecf235a67be4c3b78ac956a659e2fa90c1d078aeba5ce2d3e
switch
DONE 64 98 1699.6 1246.5 length 32 41 0 18796 21160 0 0 0.0 98 0
T 2645056dfd547e8791c3cb6772edb60b158c1f4cb2a202d3ef7af0ec206bc393
DONE 48 35 448.8 635.5 length 29 30 0 13761 14450 0 0 0.0 35 0
T 5deda48bc98c4a8ecf235a67be4c3b78ac956a659e2fa90c1d078aeba5ce2d3e
DONE 16 15 391.1 377.3 length 8 10 0 5034 5500 0 0 0.0 15 0
T afe8a988efc24b1007b31f0e32f1d424bb3fc83a619f58b96e61d5921557566a
DONE 48 35 348.1 591.0 length 33 35 0 14857 15280 0 0 0.0 35 0
T 5deda48bc98c4a8ecf235a67be4c3b78ac956a659e2fa90c1d078aeba5ce2d3e
mistral5_reset_extents_gpu_test
all reset extents GPU checks passed
```
