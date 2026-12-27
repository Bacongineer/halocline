# Mistral5 prompt batches

Run `bash evals/2026-12-27/mistral5-prompt-batches/steps.sh` from the repository root. This runs host checks only.

- [checks.txt](checks.txt) contains the build identities, regression output and suite counts. The parent is `6208a7a8` on the `halo-mistral` contribution.
- To reproduce the failures, use the new `serve/tests/test_parallel.py` and `serve/tests/test_process_lines.py` on that parent. Run the three named Python tests from `steps.sh`.
- The HTTP fixture holds two prompts in prefill. It checks per-slot progress before either reply starts. The native CPU test checks the row budget, checkpoint, resume position, final token and cancellation.
- The GPU test `mistral5_draft_restore_test` compares separate reads with a packed read. It also rejects duplicate sessions. On an idle GPU, run `build/mistral5_draft_restore_test PACK` with a Mistral5 MTP pack.

No CUDA source changed in this update. The earlier [GPU suite](../../../gates/mistral5-consolidated/gpu.txt) predates this scheduler. The new GPU case and quality sweep did not run on this build. These checks do not establish a speedup or identical output for all chunk boundaries.
