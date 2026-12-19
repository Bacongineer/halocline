# Cross-chunk scratch reuse versus the per-chunk baseline

Protocol for branches/halo-mistral/LAYERWISE-PREFILL.md. The 2026-12-19 screening runs below are recorded; the four-configuration protocol has not run yet: the base binary lacks counters, and the full comparison still needs the instrumented control build on the engineered prompts.

Card: NVIDIA GeForce RTX 4090, 24564 MiB. Power limit before each measured arm: `nvidia-smi -q -d POWER | grep -E 'Power Limit|Draw'`
and `nvidia-smi -pl <W>` to restore the standing limit; record the limit value in every result row.

## Arms and order

ABBA order per pair (control C: the base head without the slot cache, so scratch slots restart per chunk;
reuse R: the current head with the persistent slot cache), one fresh session per pair, three pairs per
configuration. Expert placement is pinned (`--expert-profile` fixed) so the arms see identical routing. The
control build is the base head without the slot cache; the reuse build is the current head.

Configurations, each exercising a different cross-chunk expert pattern:

1. Repeated experts across the boundary: a prompt engineered (by router trace) so one scratch expert is used
   by consecutive chunks. This is the reuse target; the upload counter must fall.
2. Boundary-straddling sets: a prompt whose consecutive chunks share several scratch experts. The reuse win
   and the rebind upload traffic both grow here.
3. Disjoint sets: consecutive chunks route to different scratch experts. Reuse must change nothing; the
   upload count must match the control's per-chunk uploads.
4. Cache-off single rows: the change must not alter the direct stage path.

## Measured per row

1. Greedy token equality against the control build, same prompt, same placement. Any divergence stops the
   evaluation.
2. The teardown counters (`--diag-mistral-timing`): "halo mistral5: scratch reuse: uploads=... bytes=... rebinds=..." (a `halo::log::info` line)
   per session, against the per-chunk upload count of the control build. Uploads, not routing selections, per
   the design doc.
3. Rebind traffic: the reuse build prints the rebind count; the plain path has no event wait, so the rebind
   cost shows as extra upload bytes on the compute stream. Record the chunk-loop upload issue time if a
   separate figure is wanted.
4. End to end: time to first token (prompt) and steady-state generation tokens/s, per arm.

## Results

| Arm | config | power limit (W) | greedy equal | uploads C/R | upload bytes C/R (MiB) | rebinds R | TTFT C/R | tok/s C/R |
|---|---|---|---|---|---|---|---|---|
| not run | protocol pending; see the screening sections below | | | | | | | |

Decision criteria per the design doc: adopt where the upload-byte drop survives the counter audit with equal
greedy output and no TTFT regression; reject where the rebind cost erases the saved bytes.

## 2026-12-19 multi-block screening run

Host RTX 4090 450 W. REF = base `f9c74ba` (`buildbase135`, sha 02eaa56b), NEW = head `cda0ba01` (`build135`, sha d1e9f256). `halocline-bench -p 8192 -t conv --seed 7 -r 1 -o json --no-windows -- --spec 0 --expert-cache 500 --diag-mistral-timing` (the base binary predates `--diag-mistral-timing`, so its control rows ran without the flag; the flag only gates teardown printing). Prompt 8353 tokens over 5 prefill blocks (2048 rows each). Logs under `/tmp/card8/135/`; JSON rows beside this file (`B1/B2/A1n/A2n.json`).

| Run | Arm | decode tok/s | decode_ms | prefill engine tok/s | prompt ms | scratch reuse |
|---|---|---:|---:|---:|---:|---|
| B1 | NEW | 52.3213 | 22935.2 | 116.315 | 71813.7 | uploads=16563 bytes=52794.6 MiB rebinds=12895 |
| B2 | NEW | 52.2805 | 22953.1 | 118.944 | 70226.2 | uploads=16518 bytes=52651.1 MiB rebinds=12795 |
| A1n | REF | 52.3074 | 22941.3 | 118.762 | 70333.7 | no counters on base |
| A2n | REF | 52.3072 | 22941.4 | 119.065 | 70154.9 | no counters on base |

Decode means 52.30 vs 52.31 tok/s (spreads <0.1%); prefill means 117.63 vs 118.91 (-1.08%, inside NEW spread); prompt ms +1.1%. NEW logs print `scratch reuse: uploads=... bytes=... rebinds=...`; uploads include first fills (about 3700) plus rebinds, and rebinds > 0 shows the slot cache spans multiple chunks inside grouped steps. The base binary has no counters, so the four-configuration upload-byte comparison in the protocol above still needs instrumentation on the control side or a separate counter build; this row is a screening measurement only.

## 2026-12-19 control versus reuse screening (build135ctl vs build135)

Host RTX 4090 450 W. Control = `build135ctl` (sha 8277c2b0, reuse off, instrumented), reuse = head `cda0ba01` (`build135`, sha d1e9f256). `halocline-bench -p 8192 --seed 7 -r 1 -o json --no-windows -- --spec 0 --expert-cache 500 --diag-mistral-timing`; A B B A per fixture. The multi-block prompt has 8353 tokens over 5 prefill blocks.

| Fixture | Arm | uploads | upload bytes (MiB) | rebinds | prefill engine tok/s | decode tok/s |
|---|---|---:|---:|---:|---:|---:|
| struct | control | 17276 / 17699 | 55067.2 / 56415.6 | 0 / 0 | 117.11 | 39.37 |
| struct | reuse | 17268 / 17136 | 55041.8 / 54621.0 | 13427 / 13324 | 118.39 | 39.76 |
| prose | control | 16554 / 16827 | 52765.9 / 53636.1 | 0 / 0 | 117.81 | fixture stops at 3 tokens |
| prose | reuse | 16807 / 16667 | 53572.3 / 53126.1 | 13121 / 13060 | 118.34 | fixture stops at 3 tokens |

conv (earlier, control `build135ctl` against reuse `build135`): mixed, B1 above both controls and B2 below both; the reuse rows are in the first table above. On struct, reuse mean uploads are -1.63% but the two control runs differ by 423 uploads / 1348.4 MiB, larger than the arm difference; prefill means 117.11 vs 118.39 (+1.09%). On prose, reuse uploads are +0.28% and prefill means 117.81 vs 118.34 (+0.45%).

Across struct, prose and conv the reuse build shows no consistent reduction in uploads or bytes on generic prompts; it adds about 13k rebinds per run (12,795 to 13,427 in these rows). This matches eviction between generic chunks rather than the repeated-expert configuration the protocol targets; the upload-byte benefit is not demonstrated on these runs and the feature remains a maintainer decision. The base binary (`buildbase135`) predates `--diag-mistral-timing` and has no counters, so the protocol's four-configuration full comparison still needs the instrumented control build on those configurations.
