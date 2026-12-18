# Mistral 5 text examples

Use `mistral5-text-bf16.json` to test decoding without speculative drafts. The existing `mistral5-text.json` uses the reference machine's paths and leaves drafting to the engine.

Build the engine and convert the BF16 trunk pack as described in the [branch README](../README.md). Put the pack beside the new JSON file or change the model path in that file. From the source root, run:

```sh
build-89/bin/halocline serve --config branches/halo-mistral/examples/mistral5-text-bf16.json --python .venv/bin/python
```

The server listens on `127.0.0.1:8100` with API authentication. The profile disables grammar enforcement and uses BF16 for the KV cache. The pack supplies the BF16 trunk and MXFP4 experts.

With `spec` set to `0`, the engine avoids draft generation and verification. It also loses the benefit of accepting several tokens per window. Compare against `spec` set to `4` with the same pack and prompts before choosing a profile.
