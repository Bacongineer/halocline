# Example configurations

Start with `halocline serve --config examples/halo_config.json`. Model paths are relative to the file. Settings:
[configuration](index.md). The repository's own `examples/halo_config.json` is the sparse example below, byte for byte in its settings (`tools/test_config_examples.py` checks it).

## Flash-Next on the reference machine

```json
{
  "version": 2,
  "models": [{ "model": "QFN-UD-IQ4_XS.halo", "gpu": "0", "max-context": 262144, "kv": "int8" }],
  "engine": { "resident-experts": true, "spec": 8, "prefill": "auto" },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

`resident-experts` is the default once the pack names an expert profile; it is written here to show where it goes.

## The dense 27B, default profile (262,144 tokens)

```json
{
  "version": 2,
  "models": [{ "model": "Qwen3.8-27B-UD-Q4_K_XL-vision.halo", "gpu": "0", "spec": 8, "long-context": true,
               "vision": "cpu" }],
  "server": { "host": "127.0.0.1", "port": 8093 }
}
```

`long-context` sets rotated 4-bit K and V, 262,144 tokens and the drafter's int8 ring. For the lower-KLD profile at
175,616 tokens, replace it with `"kv": "k8v4", "mtp-kv": "int8", "max-context": 175616`. Both files are in
`examples/`: `qwen38-27b.json` and `qwen38-27b-k8v4.json`. `vision` needs a pack with the projector, and on a 24 GB
card it has to be `cpu` at 262,144 tokens. The dense guide explains the two profiles
([Qwen3.8-27B](../models/qwen38-27b.md#two-profiles)).

## Both models on one card

Run one server per model and put the Halocline console in front: it starts the model a request names, stops the other
first, and answers on one port ([console](../console.md)). Each model keeps its own config file, like the two above.

## A smaller Ada card

Lower the context and let the engine size the expert cache from the free VRAM:

```json
{ "version": 2,
  "models": [{ "model": "QFN-UD-IQ4_XS.halo", "gpu": "0", "max-context": 65536, "kv": "int8" }],
  "server": { "host": "127.0.0.1", "port": 8080 } }
```

Placement and speed change with the card; re-run the quality gate before trusting a number from this repo
([the reference machine](../internal/SPECS.md)).
