# 2026-12-17 Mistral 5 Nano pack conversion on aphotic (CPU only)

Host: aphotic (CPU only; no GPU job, no live service/console/Berth touch). Raw checkpoint:
`/mnt/models/hf/mistral-5-nano-preview` (4 shards, 60,861 tensors). Disk free before: 342 GiB.
Converter worktree: `/home/tcrypt/wt-halo-mistral-vision` at commit `629a1f5` (tools/convert/mistral5.py and
tools/model_file.py, the only files transferred). Python on aphotic: 3.14.10; numpy 2.5.5 present (used by
`--trunk mxfp8`; the rest of the converter is stdlib).

The existing text pack `/mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo` was read only for the chat template
and left untouched (size 59,999,661,159 bytes, mtime 2026-12-17 12:29:45 -0700). No combined vision+MXFP8 pack was
created. Both new packs and all logs remain on aphotic; `/mnt/models` now has 234 GiB free.

## Transfer and template extraction

Transferred `tools/convert/mistral5.py` (112,361 bytes, sha256 `b02a9e8cfa869add2582db508e5af0d543fe645ba47b63e87c655672877ec92c`)
and `tools/model_file.py` (17,030 bytes, sha256 `e40635d99cb0f7df73001ac4b570e13ead16ec76730ee8a66f6eff4a230f0a3f`) from a
temporary omarchy HTTP server (`python3 -m http.server 8731 --bind 0.0.0.0`) to
`/home/tcrypt/mistral-convert/tools/{convert/mistral5.py,model_file.py}` via `urllib.request` from aphotic over the
tailnet IP (10.0.0.52 timed out; 100.65.34.37 worked). Remote sha256 matched the local files.

Template extracted read-only from the existing text pack with `tools/model_file.ModelFile` on aphotic:

```sh
python3 - <<'PY'
import sys, hashlib
sys.path.insert(0, '/home/tcrypt/mistral-convert/tools')
from model_file import ModelFile
m = ModelFile('/mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo')
data = m.read('tokenizer/chat_template.jinja')
open('/home/tcrypt/mistral-convert/chat_template.jinja', 'wb').write(data)
print(len(data), hashlib.sha256(data).hexdigest())
PY
```

Result: 65 bytes, sha256 `cf14acc896c31b582fbd6f104509255474ff40bdfec27148375b825db10a6585` (10 pack sections).

## Commands and timings

Run from `/home/tcrypt/mistral-convert` (logs: `vision-convert.log`, `vision-verify.log`,
`mxfp8-convert.log`, `mxfp8-verify.log`, `packs-sha256.log` in this directory and in
`/home/tcrypt/mistral-convert/` on aphotic). Each ran in its own background process; elapsed values are wall seconds
printed by the wrapper around the command.

```sh
python3 -u tools/convert/mistral5.py --checkpoint /mnt/models/hf/mistral-5-nano-preview \
    --out /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp-vision.halo \
    --chat-template /home/tcrypt/mistral-convert/chat_template.jinja --vision
python3 -u tools/convert/mistral5.py --checkpoint /mnt/models/hf/mistral-5-nano-preview \
    --verify /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp-vision.halo \
    --chat-template /home/tcrypt/mistral-convert/chat_template.jinja
python3 -u tools/convert/mistral5.py --checkpoint /mnt/models/hf/mistral-5-nano-preview \
    --out /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp-mxfp8.halo \
    --chat-template /home/tcrypt/mistral-convert/chat_template.jinja --trunk mxfp8
python3 -u tools/convert/mistral5.py --checkpoint /mnt/models/hf/mistral-5-nano-preview \
    --verify /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp-mxfp8.halo \
    --chat-template /home/tcrypt/mistral-convert/chat_template.jinja
sha256sum /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp-vision.halo \
    /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp-mxfp8.halo
```

| Step | Result | Verifier elapsed | Total wrapper elapsed |
|---|---|---:|---:|
| vision convert (`--vision`) | exit 0, 10 sections, 58.989 GiB, converter 290.2 s | — | 351 s |
| vision verify | exit 0, 0 mismatches | 167 s | 167 s |
| mxfp8 convert (`--trunk mxfp8`) | exit 0, 9 sections, 54.547 GiB, converter 297.2 s | — | 352 s |
| mxfp8 verify | exit 0, 0 mismatches | 191 s | 191 s |
| sha256sum both packs | exit 0 | — | 60 s |

## Packs, sizes, hashes

| Pack | Sections | Bytes | GiB | SHA-256 |
|---|---:|---:|---:|---|
| `/mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp-vision.halo` | 10 | 63,338,652,901 | 58.989 | `5896d33c010493f11544339474661115156c1c869ea68ddfa374dbf193cc3968` |
| `/mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp-mxfp8.halo` | 9 | 58,569,664,682 | 54.547 | `57ab18e0dd274498585043db585412c9643bb3bf6bd906e6a59bd7e2cf5b64db` |

Section facts from the conversion logs: vision pack `gguf` 9.611 GiB (1193 tensors, BF16 trunk) + `vision/mmproj`
3.110 GiB (276 BF16 tensors) + experts 46.219 GiB (29 x 512 x 3,342,336 bytes). mxfp8 pack `gguf` 8.281 GiB
(1193 tensor records, MXFP8 trunk) + experts 46.219 GiB; vision skipped (276 tensors, 3.110 GiB).

## Verify output (both packs)

```text
verify: 1193 gguf tensors ...
verify: experts 29 layers x 512 ...
verify: 0 mismatches
verify: OK (0 mismatches)
```

Both exit codes 0. The mxfp8 verify re-quantizes every one of the 112 `qscale_weight` pairs from the checkpoint and
compares codes and UE8M0 scales; the vision verify parses `vision/mmproj` and compares all 276 tensors to their source
shards.

## Issues

- No conversion or verify failures.
- The `--trunk mxfp8` path imports numpy (2.5.5 on aphotic); the rest of the converter is stdlib-only.
- The 10.0.0.52 LAN address was not reachable from aphotic for the temporary HTTP transfer; the tailnet address
  `100.65.34.37` worked for both the transfer and the log return.
- No GPU validation was done (packs are only converted and verified on CPU).
