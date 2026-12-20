# Compare one MTP draft with longer windows

## Restore diagnostics (2026-12-19)

This section supersedes the call order and log format in the original study plan below. The width study remains open.

`--draft-log FILE` enables CUDA events for the Mistral session. The solo request log uses this format:

```text
W T a from_sfx lead window tail draft n_requested n_drawn decode_restore_ms draft_restore_ms c0..
```

`T` counts verified rows, including the anchor. The `window` column measures elapsed time, not width. The draft span and counts describe the proposals for this window. The two restore fields describe work in this round:

- `decode_restore_ms` measures a rollback in `decode_window` before verification. It can restore state from the previous window.
- `draft_restore_ms` measures a rollback in `draft_begin` before the next draft. It can restore state from the current window.

`settle` records events around `slot_to_state` on the session stream. They bracket the GDP and convolution copies, not history updates or all of `settle`. The session reads the events after the existing stream synchronization in `decode_window` or `draft_end`. A call without a restore reports zero. The fields overlap the host spans. Do not add them to the round time. Logging adds event and file I/O overhead. The bench reader still uses the first six fields.

For a forced solo run, use a fresh log and the same prompt and placement as the control. Compare its protocol output with the control from the unmodified policy:

```sh
python3 branches/halo-mistral/evals/2026-12-19/draft-window/check.py CONTROL.out FORCED.out FORCED.log WIDTH
```

The checker expects one greedy generation with `--spec 4` and no prompt lookup. It checks draft-side attribution and allows the output limit to truncate the last window. The `mistral5_draft_restore_test` fixture rejects rows before each caller. It checks both restore times and checks for zero after full acceptance or prior settlement. See [the run record](evals/2026-12-19/draft-window/run-record.txt) for the commands and results.

## Original study plan

[llama.cpp #35025](https://github.com/ggml-org/llama.cpp/pull/35025) reports a workload where one draft beat three on Metal. That result does not predict Ada performance.

## What the engine does today

The engine already sizes each draft window per round. `halo::spec::DraftPolicy` (src/spec/draft_policy.cpp) learns two things as a session runs: the round time of each window size, and the chance that each of the drafter's positions is accepted. `DraftPolicy::window` takes the width whose expected tokens per millisecond is the largest (src/spec/draft_policy.cpp:163-180), and the request loop applies it at `draft_window()` (src/program/serve/session_engine.cpp:429-437). `--spec 4` is a cap on that width, not a fixed window, so running `--spec 0/2/4` does not compare fixed widths.

Halocline counts the anchor in the window. A window of N rows carries the anchor plus up to N-1 drafts, and `drafts_ahead` caps what a round asks the drafter for at `max_window()-1`, at least 2 (src/program/serve/session_engine.cpp:31). With the Mistral 5 4-row cap, a round requests 2 or 3 drafts and keeps the third as spare. The policy picks among 1, 2, 3 and 4; a 4-row window is reachable, and its extra row is paid for before it is tested.

A rejected window does not restore at the round that rejected it. `settle` rolls the rejected rows' state back at the start of the next window's `decode_window` (src/models/mistral5/model.cpp:1143, 1456-1479), so the round timer charges that work to the next window. The restore/settle cost will be instrumented separately as the review requested: a dedicated timing value and log field around the `settle` call in `decode_window`, reported per window, rather than inferred from paired log lines. The study has not run yet.

## Measure

Two tools, both already wired:

- `--draft-window N` caps every timed solo draft window at N rows. It asks the drafter for N-1 drafts and clamps the verified window to `n_drawn + 1`, `max_window()` and the context left in the request, so a drafter that stops early never leaves a stale draft row verified. `--draft-window` takes 0 (the policy chooses) or a width of 1 to 4; any other non-integer or out-of-range value fails at startup with the accepted values in the message. The policy still observes every round, but a forced run's observations differ from an auto run's because it sees the forced widths; keep auto and forced runs separate. Prompt lookup is off while it is on. It applies to a solo request; a batched slot keeps its policy, because a slot's width comes from its own policy (`src/program/serve/session_engine.cpp:672`), not from `draft_window()`.
- `--draft-log FILE` writes one line per window: `W T a from_sfx lead window tail draft n_requested n_drawn c0..`. The `window` column opens with the settle that rolls the PREVIOUS window's rejected rows back, so a rejection's cost appears in the next line, not in the line of the round that caused it. The separate settle field is not in this log yet. `draft`, `n_requested` and `n_drawn` describe the drafts verified in THIS window: its draft-begin-to-draft-end span and what the round asked for and drew. They are captured before `draft_next` starts the following round. `halo bench` reads the first six fields as before.

Compare the forced widths 1, 2, 3 and 4 against the same prompts, then compare them with the policy's own choices (`--draft-window` off). A width is only reached when the drafter returns N-1 drafts; otherwise the verified window is clamped to what was drawn, which the log makes visible. Compare total elapsed time per committed token, not acceptance alone; the log's `window` column is not the cost of one window unless the previous round's rejections are counted too. Separate prose, structured output and repetitive text. `n_requested` and `n_drawn` separate a drafter's limit from the policy's choice, so a drafter that draws 3 cannot be read as a width-4 win. Report cache placement with the timing: disabling drafting can release expert slots, and the counters at `done_counts` show the shift. State the model context, and state whether expert slots per layer stay pinned between the `--spec 0` and drafting arms: the cache is sized from `cache_layers_`, which is 29 layers with drafting on (`kExpertLayers`, the 28 MoE layers plus the MTP layer) and 28 with it off (`kMoeLayers`) at `src/models/mistral5/model.cpp:921`. A wider arm with one fewer cached layer must not be read as a pure width win.

## Change

If workloads favor different widths, prototype a request-local cap on the draft count. Use recent completed windows and require a sustained difference before switching. Keep explicit user limits and context bounds. Keep defaults unchanged until matched comparisons show a repeatable benefit.

## Acceptance checks

Check greedy identity through rejection and end-of-context cases. Check the log's counts against the engine's own draft counters, so a widened window cannot be recorded as a narrow one. Keep the batch slot path unforced and say so in the results, so a forced run is never read as a batched one.
