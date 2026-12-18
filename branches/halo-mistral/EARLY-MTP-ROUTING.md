# Start draft routing before Mistral attention

Design only for `halo-mistral` at `20d1888`. This proposal changes scheduling, not the draft count in #134 or the history calculations in #138.

### Why this can work

In `src/models/mistral5/model.cpp`, compare `Session::mtp_step` with `Session::forward_rows`. The target already schedules the shortcut router before attention. The draft step waits until after `d.shared_w2`, although its router consumes `mtp_x_`, not `mtp_res_`.

### Implementation plan

1. Record a baseline trace of `mtp_step` with drafting enabled. Locate the host wait on `router_event_` and the first read of `router_ids_host_`. Stop if this wait has no measurable cost.
2. In `mtp_step`, locate `proj(d.linear, ...)`. Immediately after this projection, normalize `mtp_x_` with `d.shortcut_norm` into `mtp_routed_in_`.
3. Move the `d.gate` projection, `router_topk`, device-to-host ID copy and event recording together. Preserve the existing error checks and stream. Remove the original copies of those calls.
4. Keep attention, KV writes and the shared branch in their current order. Keep `d.down` before the host wait. Wait on the recorded event immediately before `prepare_experts(kMtpLayer, ...)`.
5. Confirm that no intervening operation overwrites `expert_w_dev_`, `mtp_routed_in_` or the ID buffers. Keep routing, cache mutation and expert execution in draft order. Do not introduce a second stream or move the target router.

### Validation and rejection

Build `halocline`, `mistral5_router_test` and `mistral5_verify_state_test` with `BUILD_TESTING=ON`. The existing tests alone cannot detect a stale event. Add a two-step fixture with distinct consecutive router selections. Require ordered IDs and weights to match the original sequence at both steps. Prove that reusing the first selection fails the second check.

Compare `--spec 2` and `--spec 4` separately against their own baselines. Include rejection and continuation. Use `--spec 0` as an unaffected control. Check draft IDs, acceptance counts, final tokens and cache placement. Reject a shorter wait that does not improve time per committed token.
