# gdp-active with MTP active

The GDP window test passed. All greedy replies matched. The engine reported draft offers in every reply.
The earlier spec-zero profile bypassed multi-row verification. The [active ABBA screen](../../2026-12-20/gdp-draft/) compares fresh engines with drafting enabled.

Release sm_89, RTX 4090, driver 620.85.02, 450 W. Mistral-5-Nano-MXFP4-mtp.halo, BF16 KV.
Each engine had 124 expert slots per layer. `halocline.service` stayed inactive during these Berth checks.
Last service activation: 2026-12-18 20:59:43 EST. NRestarts=0. These are correctness runs, not ABBA timings.

Set `PACK` to the model path. Build from the checkout root. Use an isolated GPU for the checks.
Repeat the configuration and engine command on the control revision below. Build only `bin/halocline` there.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5 -DBUILD_TESTING=ON
ninja -C build bin/halocline mistral5_gdp_window_test
build/mistral5_gdp_window_test
build/bin/halocline --model "$PACK" --serve --max-context 8192 --expert-cache 500 --spec 4
```

Use the comma-separated IDs in `data/bench`. A is `struct.ids`. B omits the first three IDs of `conv.ids`.
C omits the first four IDs of `prose.ids`. Send `GEN LIMIT temperature=0 seed=43 IDS` after `READY`.
Wait for each `DONE` before the next request. Send `QUIT` after the last reply.
Use A64, B48, C32 in each build. The control and candidate ran in separate allocations.
The digit suffix sets LIMIT. Compare all `T` lines including newlines. The `T` hashes below cover only those lines. All hashes use SHA256.
The two draft counts after `length` are accepted and offered. The next field counts reused tokens.

Use `draft` for `CASE`. Run the commands below from the checkout root. Use a fresh engine for each case.
Send the printed lines one at a time as described above. Do not pipe all requests at once.
Save the complete stdout and stderr streams as `OUT` and `ERR`. The second command checks these files.

```sh
python3 branches/halo-mistral/evals/2026-12-19/gdp-active/steps.py CASE
python3 branches/halo-mistral/evals/2026-12-19/gdp-active/steps.py CASE OUT ERR
```

```text
candidate 4252f39d3d2631dc6ff35a427a546036220067a4
bin/halocline 0bc46b08d8d73484564165e04bbfaaa5bde928c4eead02c1ea14d1a64811740b
mistral5_gdp_window_test 05dbe6979aabdb0ee99926da9ee40a473701d7236551b3733419c631dba22425
load averages before launch: 6.37 3.92 4.32
DONE 64 98 1635.7 1205.6 length 33 45 0 19579 22000 0 0 0.0 98 0
T 2645056dfd547e8791c3cb6772edb60b158c1f4cb2a202d3ef7af0ec206bc393
DONE 48 35 606.2 614.7 length 32 33 0 14299 15010 0 0 0.0 35 0
T 5deda48bc98c4a8ecf235a67be4c3b78ac956a659e2fa90c1d078aeba5ce2d3e
DONE 32 15 235.0 436.3 length 21 24 0 10033 10670 0 0 0.0 15 0
T 609a6f01c5fb1b21122b7a50052cd301928935b08094ce24a6f6b72c44c139b9
control 20d1888afd9c0c69c34e468a9e3f4bffd538ec54
bin/halocline 0380b89580aec6f8f591310949099532421184f8e7ffe86172fc992056243ab7
load averages before launch: 4.94 3.82 4.26
DONE 64 98 1925.7 1656.1 length 38 63 0 23559 26230 0 0 0.0 98 0
T 2645056dfd547e8791c3cb6772edb60b158c1f4cb2a202d3ef7af0ec206bc393
DONE 48 35 587.4 669.2 length 33 33 0 14061 14720 0 0 0.0 35 0
T 5deda48bc98c4a8ecf235a67be4c3b78ac956a659e2fa90c1d078aeba5ce2d3e
DONE 32 15 249.3 499.8 length 21 24 0 10067 10670 0 0 0.0 15 0
T 609a6f01c5fb1b21122b7a50052cd301928935b08094ce24a6f6b72c44c139b9
mistral5_gdp_window_test
all gdp window parity tests passed
```

## Device profile (2026-12-19)

The [device test output](device-test.txt) includes the kernel profile for `4252f39` at 450 W.
Each time covers a four-row stage. The convolution stage launches q, k and v separately.
The window kernels write intermediate slots. The per-token timing omits the separate slot copies.
The rates use logical bytes from `tests/models/mistral5/gdp_window_test.cpp`, not hardware counters.
