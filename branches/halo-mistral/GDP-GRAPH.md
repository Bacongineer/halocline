# Capture the single-token GDP mixer

Design draft for `halo-mistral`. This proposal targets launch overhead in the Gated DeltaProduct mixer. It adds no runtime code or performance claim.

### Implementation plan

- Extract the `mixer_kind == 0` sequence from `Session::forward_rows` in `src/models/mistral5/model.cpp`. Reuse the same launch function for direct execution and capture.
- Limit the experiment to single-token BF16 decode without profiling, image overrides or row checkpoints. Keep multi-row verification and prefill unchanged.
- Capture the input projections, convolution updates, `gdp_recurrence`, gated normalization and output projection. Stop before the residual write. Keep router copies, host waits, expert selection and position-dependent sparse attention outside the graph.
- Bind each executable graph to its session and layer. Use the layer's actual state and history addresses. Launch on the existing compute stream after the router event, preserving overlap with host work.
- Execute each state update exactly once. Never replay a failed launch as a direct call. Report capture errors and destroy graph resources before releasing any referenced buffer.

### Decision criteria

Compare direct execution and replay for consecutive tokens, a state reset and a new session. Check recurrent state, convolution history, logits and greedy tokens. Measure capture cost, graph memory and steady-state latency separately. Reject the change if graph launches or lost expert cache capacity offset the savings.

This experiment does not require either read-ahead draft. Keep placement fixed when comparing it with the workspace proposal in #130.
