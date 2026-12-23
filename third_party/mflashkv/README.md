# MFlashKV

CUDA-local MFlashKV sources from `MiniMax-AI/MFlashKV` commit
`839b4521682330b5d88a4cdbbef593831fce250f`, with these local fixes:

- Support 128-entry NVMe queues.
- Align local queue mmap length checks.
- Fix the DMA-BUF callback for the running kernel.

The CUDA-local initiator headers and sources and the local target module sources
are included. See `LICENSE` for the MIT license.
