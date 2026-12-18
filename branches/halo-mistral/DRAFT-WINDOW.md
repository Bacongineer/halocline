# Price a single MTP draft against longer windows

Design only. [llama.cpp #35025](https://github.com/ggml-org/llama.cpp/pull/35025) reports a workload where one draft beat three on Metal. That result does not predict Ada performance. The existing no-draft profile in #126 provides a control, not a window selection policy.

### Implementation plan

- Compare `--spec 0`, `--spec 2` and `--spec 4` before changing policy. Halocline counts the anchor in the window. `--spec 2` therefore permits one draft, not two.
- Instrument `Session::draft_begin` and the verifier separately. Record requested drafts, actual drafts, accepted prefixes, rejected rows and committed tokens. Include state restoration in the cost.
- Compare total elapsed time per committed token, not acceptance alone. Separate prose, structured output and repetitive text.
- If workloads favor different widths, prototype a request-local cap on the draft count. Use recent completed windows and require a sustained difference before switching. Keep explicit user limits and context bounds.

### Acceptance checks

Check greedy identity through rejection and end-of-context cases. Report cache placement because disabling drafting can release expert slots. Keep defaults unchanged until matched comparisons show a repeatable benefit.
