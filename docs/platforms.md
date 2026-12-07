# Platforms

Linux x64, NVIDIA Ada (sm_89). The engine checks the compute capability at start and refuses anything else, and the
build refuses any `CMAKE_CUDA_ARCHITECTURES` except 89.

| | Linux |
| --- | --- |
| OS | x86-64, AVX2 (AVX-512 used when present) |
| Compiler, build | GCC with C++20 support (16.2.1 on the reference machine), CMake 3.24+, Ninja |
| CUDA, Python | 13.0 or newer, 3.10+ |
| Driver | 615 branch or newer (615.78.08 and CUDA 13.4 on the reference machine) |

## Build and install

`BUILD_TESTING` is off by default, so give it when you want the suites:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON
ninja -C build
ctest --test-dir build -L cpu -j 16 --output-on-failure
cmake --install build --prefix ~/.local      # halocline on PATH: building.md, "Installing"
```

`halocline`, `halocline-bench`, `halocline-probe` and `halocline-vision` land in `build/bin/`. `ctest -L gpu` runs the
kernel suite and needs the card to itself; [`docs/testing.md`](testing.md) lists what each suite covers.

## Windows: WSL2

Windows users run the Linux build inside WSL2 (Ubuntu 24.04 or newer, the NVIDIA Windows driver, the CUDA toolkit for
WSL). It is the same binary with the same kernels, so the quality gates hold unchanged. Two things differ: the driver
pages GPU memory under WSL2, so a few floors are higher (`--vram-reserve-mib` is at least 256 MiB, and the pinned host
budget is smaller), and a pack read from `/mnt/c` crosses the 9P bridge, so keep packs on the WSL2 filesystem. A WSL2
bench row is its own machine row. There is no native Windows build. The setup steps and the current status are in
[windows.md](windows.md).

## Platform code

OS code lives only in `src/platform/` and `include/halo/platform/`. Anywhere else there is no `_WIN32`, `_MSC_VER`,
`__linux__`, `<windows.h>`, `<sys/mman.h>`, `<unistd.h>` or raw OS call (mmap, madvise, pread, pthread/affinity,
fork/exec/pipe, dlopen, /proc or /sys reads); `tools/check_platform_boundary.sh` enforces it against an allowlist that
may only shrink.

The seams have one implementation each, Linux (with the WSL2 differences above). The Windows bodies carried from
Basalt v0.4.1 (`d3b75742`) were removed in `575a92c0`, the last of the native Windows build in 0.5.0.

## FFmpeg for video

Video input loads FFmpeg's shared libraries at run time: `libavformat.so.N`, `libavcodec.so.N`, `libavutil.so.N` and
`libswscale.so.N` of release 6, 7, 8 or 9, newest first. Nothing is linked or shipped, and the libraries must
all be from one release. On Linux the distribution's runtime packages provide them
(for example `libavformat.so.62` for FFmpeg 8), found by the system loader. Without them video is off and the server
says why.

GPU decoding needs an FFmpeg build with NVDEC and a card with room for its surfaces; a stream NVDEC refuses, or one
whose surfaces do not fit, decodes on the CPU with the same pixels.
