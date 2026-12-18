# Read Mistral experts during startup

Add `--prefetch-experts` to the Mistral command to test sequential reads during weight upload and inference. The option is off by default. Use `--spec 0` to exclude the draft layer from the read.

The reader uses a fixed buffer and does not pin memory. The operating system can evict pages at any time. Reading unused experts can increase disk traffic and displace useful pages. Compare total startup and generation time, not just the first prompt after loading.

The loader rejects this option with expert pinning. Startup fails if the reader cannot open the pack, seek to the section or start its thread. A subsequent read failure stops the reader and logs a warning. The normal mapping still serves inference. Model teardown requests cancellation and waits for the current read before releasing the mapping.
