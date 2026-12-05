# Example configurations

Each example is one config file for one server. Start a server with it:

```sh
halocline serve --config examples/halo_config.json
```

Model paths are relative to the file. Every setting is in the [configuration reference](index.md). The repository's
own `examples/halo_config.json` is the first example below, setting for setting; `tools/test_config_examples.py` checks it.

## Flash-Next on the reference machine

```json
{
  "version": 2,
  "models": [{ "model": "QFN-UD-IQ4_XS.halo", "gpu": "0", "max-context": 262144, "kv": "int8" }],
  "engine": { "resident-experts": true, "spec": 8, "prefill": "auto" },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

`resident-experts` is already the default when an expert profile is found for the pack. It is written here to show
where an engine setting goes.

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
`examples/`: `qwen38-27b.json` and `qwen38-27b-k8v4.json`. `vision` needs a pack with the projector. `cpu` keeps the
image encoder off the card. `dynamic` runs it on the card at 262,144 tokens too, in the borrowed prompt workspace, with
the time to the first token on an image down from 14.4 s to 0.53 s
([`halocline-vision-lend`](../../evals/2026-11-21/halocline-vision-lend/)). The dense guide explains the two profiles
([Qwen3.8-27B](../models/qwen38-27b.md#two-profiles)).

## Two models on one card

A server process serves one model. Run one `halocline serve` per model, each with its own config file like the two
above, and put the Halocline console in front: it starts the model a request names, stops the other first, and
answers on one port ([console](../console.md), [the model entry](models.md)).

## A smaller Ada card

Lower the context and let the engine size the expert cache from the free VRAM:

```json
{ "version": 2,
  "models": [{ "model": "QFN-UD-IQ4_XS.halo", "gpu": "0", "max-context": 65536, "kv": "int8" }],
  "server": { "host": "127.0.0.1", "port": 8080 } }
```

Placement and speed change with the card. Run the quality gate on your card before you rely on a number from this
repository; the numbers here come from [the reference machine](../internal/SPECS.md).
