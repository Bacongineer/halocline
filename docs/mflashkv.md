# MFlashKV backend

This project adds an experimental MFlashKV backend for Halocline QSA KV streaming. It uses the upstream `T-Crypt/Halocline` `main` branch as its base.

## Dependency

The build uses `/home/sam/MFlashKV` with `MFLASHKV_IO_DEPTH=128`. The MFlashKV target must be running with one available QID. The current target uses controller `0000:0c:00.0` and queue depth 128.

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DBUILD_TESTING=ON -DHALO_MODELS=qwen4exp -DCUDAToolkit_ROOT=/opt/cuda \
  -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build --target halocline mflashkv_layout_test mflashkv_kv_parity -j 8
```

## Tests

```sh
build/mflashkv_layout_test
build/mflashkv_kv_parity
```

`mflashkv_layout_test` runs on CPU. `mflashkv_kv_parity` needs the RTX 4090 and the running MFlashKV target. Do not run it without an operator window.

## Current scope

- The backend is implemented for QSA decode append and resolve paths.
- One shared MFlashKV QID is used sequentially by all layers.
- Each Halocline KV block uses two 4 KiB NVMe pages.
- Each allocated NVMe region is zeroed during backend initialization.
- Prefill, conversation restore, and verify paths still use the pinned host mirror.
- The backend is not enabled by a CLI flag. `qsa_set_mflashkv` is currently for the parity test.
- GPU acceptance requires an operator window.
