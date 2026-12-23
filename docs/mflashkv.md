# MFlashKV backend

This project adds an experimental MFlashKV backend for Halocline QSA KV streaming. It uses the upstream `T-Crypt/Halocline` `main` branch as its base.

## Dependency

The build uses `/home/sam/MFlashKV` with `MFLASHKV_IO_DEPTH=128`. The MFlashKV target must be running with one available QID. The current target uses controller `0000:0c:00.0` and queue depth 128.

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DBUILD_TESTING=ON -DHALO_MODELS="qwen4exp;qwen35" -DCUDAToolkit_ROOT=/opt/cuda \
  -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build --target halocline mflashkv_layout_test mflashkv_options_test mflashkv_kv_parity -j 8
```

## Tests

```sh
build/mflashkv_layout_test
build/mflashkv_options_test
build/mflashkv_kv_parity
```

`mflashkv_layout_test` and `mflashkv_options_test` run on CPU. `mflashkv_kv_parity` needs the RTX 4090 and the running MFlashKV target. Do not run it without an operator window.

## Enable

Run with `CAP_SYS_RAWIO` and access to `/dev/mflashkv_target`, for example through `sudo -n`. Pass `--mflashkv` with `--kv-resident N`, where N is greater than zero, and use a context longer than N cells so streaming activates. The backend then replaces the pinned host mirror for the streamed QSA layers. The local target retires the claimed QID when the process exits; reload `mflashkv_target` before the next run.

## Current scope

- The backend supports QSA decode append and resolve.
- Prefill stages prior blocks and appends new cells through MFlashKV.
- Conversation snapshot save, restore, copy, and verify use ranged MFlashKV I/O.
- Solo verify windows use MFlashKV for streamed layers.
- Batch verify windows refuse MFlashKV explicitly.
- One shared MFlashKV QID is used sequentially by all layers.
- Each Halocline KV block uses two 4 KiB NVMe pages.
- Each allocated NVMe region is zeroed during backend initialization.
- GPU acceptance requires an operator window.
