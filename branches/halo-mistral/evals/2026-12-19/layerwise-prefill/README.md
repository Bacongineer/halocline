# Cross-chunk scratch reuse versus the per-chunk baseline (pending the GPU window)

Protocol for branches/halo-mistral/LAYERWISE-PREFILL.md. Not run yet: the GPU is occupied by the serving engine.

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
| pending | | | | | | | | |

Decision criteria per the design doc: adopt where the upload-byte drop survives the counter audit with equal
greedy output and no TTFT regression; reject where the rebind cost erases the saved bytes.
