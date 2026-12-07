# Windows: WSL2 setup (experimental)

Halocline has no native Windows build. Windows users run the Linux build inside WSL2, the Windows Subsystem for Linux.
The binary and the kernels are the same as on Linux, so the quality checks hold. This page is experimental until a few
Windows users have run it and posted a bench row.

## What you need

- Windows 10 or Windows 11 with WSL2 and GPU support. Microsoft's [WSL install guide](https://learn.microsoft.com/en-us/windows/wsl/install)
  and NVIDIA's [CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) list the current
  requirements.
- Ubuntu 24.04 or newer inside WSL2.
- The NVIDIA Windows driver on Windows. WSL2 uses the Windows driver, not a Linux driver installed inside the
  distribution.
- The CUDA toolkit for WSL inside Ubuntu. The reference Linux build runs CUDA 13.4; [platforms](platforms.md) requires
  13.0 or newer.
- One NVIDIA Ada card with compute capability 8.9. The build refuses anything else.

## Set up

1. Install WSL2 and Ubuntu. In PowerShell as administrator:

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

   Reboot if the installer asks, then open Ubuntu and create the Linux user. If WSL is already installed, update it
   with `wsl --update`.

2. Install the NVIDIA Windows driver. Use the normal Windows driver package. Do not install a Linux NVIDIA driver
   inside WSL.

3. Check the card from inside Ubuntu:

   ```sh
   nvidia-smi --query-gpu=name,compute_cap --format=csv
   ```

   The output has to include `8.9`. If `nvidia-smi` is missing, update the Windows driver and run `wsl --update`.

4. Install the CUDA toolkit for WSL, following NVIDIA's guide. Then install the build tools:

   ```sh
   sudo apt update
   sudo apt install -y build-essential cmake ninja-build python3-venv git
   ```

5. Clone the repository into the Linux filesystem, not `/mnt/c`:

   ```sh
   git clone https://github.com/T-Crypt/halocline.git ~/halocline
   cd ~/halocline
   ```

   Keep the repository and the packs under your Linux home. A pack read from `/mnt/c` crosses the 9P bridge and is
   slower.

6. Build, test, convert, check quality and serve with the [README quick start](../README.md#quick-start). The commands
   are the same as on Linux. The GPU suite needs the card alone.

## What differs from Linux

- The driver pages GPU memory under WSL2, so the engine raises the VRAM reserve floor to 256 MiB
  (`--vram-reserve-mib`) and pins a smaller host budget. Do not lower the floor.
- Keep packs on the WSL2 filesystem. A pack on `/mnt/c` crosses the 9P bridge.
- A WSL2 bench row is its own machine row. The row records the system as `WSL2`, so it is not mixed with native Linux
  rows.
- There is no native Windows build and no Docker path.

## Report a run

If it works, post a bench row:

```sh
build/bin/halocline-bench --community --model PACK.halo --submitter YOUR_NAME
```

Open a pull request with the row. [Community runs](community.md) explains the preset and what a row records. If it
fails, open an issue with the command, the full output, `nvidia-smi`, and the WSL2, driver and CUDA versions.

## Status

Experimental. The engine detects WSL2 and applies the WSL2 memory floors. The build and the full quality gate still
need a few Windows users to test them. Until those rows exist, treat WSL2 numbers as unverified.
