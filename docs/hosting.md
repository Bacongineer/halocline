# Hosting on your CPU

The sparse model keeps the experts it cannot fit in VRAM in page-locked RAM, and your CPU computes the ones a token
routes to that are not in the VRAM cache. This page says what in your host decides that time, what to measure before
you change a setting, and what the reference machine measured. Every number here comes from
[`evals/2026-12-06/pcie-frac-cpu-matrix`](../evals/2026-12-06/pcie-frac-cpu-matrix/README.md); measured on one RTX
4090 at 350 W with an i9-14900K.

## What decides the CPU's share of decode

On the shipped sparse pack, decode runs the device-planned MoE tail: the GPU plans each layer, computes the experts in
its cache, and hands the rest to the CPU expert pool. The pool's time is the cost of reading those experts from RAM.
On the reference machine the pool read the missed experts at about the rate `halocline-bench --hardware` measures for
RAM: AVX2 alone already reaches it, so a wider vector unit does not shorten decode there.

Two things set the pool's time per window:

- **How many experts miss the VRAM cache.** That depends on the card's VRAM, not the CPU. At about 90% hits (a 4090
  at any served context) the pool's time sits beside the GPU's and decode barely moves with the CPU. With a smaller
  cache (a 16 GB or 12 GB card) the pool's time grows several times over and decode follows the CPU.
- **The RAM read rate the pool reaches**, which is the platform's memory bandwidth and the cores it takes to fill it.

## pcie_frac

The startup line `PCIe probe: N GB/s host->device ... -> pcie_frac F` sets the share of missed experts the GPU reads
over PCIe instead of the CPU. **On the device-planned tail that share is not used**: each missed expert goes to the
CPU pool whatever the probe reads. The reference machine measured zero PCIe experts per layer-window at every
`pcie_frac` from 0 to 1, with decode inside run-to-run noise, at about 90% hits and with the cache cut to a half and a fifth.
A low probe reading therefore does not move decode work onto your CPU on this pack.

`pcie_frac` applies only when the device-planned tail is off: the engine logs `the device-planned MoE tail is off:` with
the reason (a non-native pack, every expert resident, an expert format the kernels do not cover, a window too large).

Batch windows (`--parallel`) have their own PCIe share on the device-planned tail. It balances the measured host RAM
read rate against the startup link probe; below 8 GB/s it stages nothing. The rates are logged at start.

## A low PCIe reading

The probe copies 64 MiB of pinned memory in bursts until the card's link reports its device maximum in sysfs
(`max_link_speed` and `max_link_width`), times three more bursts there, and keeps the fastest. Three more, because sysfs
reports a retrained link one burst late. A link already at its maximum is done in three bursts. A link that cannot reach
the maximum its device names, a card wider than the slot it sits in, drives the bound of 32 bursts instead (2 GiB, under
a second even at Gen1), and its best burst is that slot's real figure, about half of x16, which is the share the default
gives an x8 link. A burst therefore reads what the link's state allows, not what the copy costs: on the other machine
this engine serves from (an RTX 4090 at 450 W with a Ryzen 9 7950X3D), a card quiet for three minutes retrained under
the eleventh burst, reading 3.4 GB/s up to it, 18.8 through it and 26.8 after. On the reference machine the link idles
at Gen1 and still reads 23.9 GB/s on every burst, and even a cold 1 MiB copy reads above 20 GB/s, so it trains up well
inside the first burst there.

A trained reading near 7 GB/s still matches a link that carries about 8 GB/s: Gen4 x4, Gen3 x8 or Gen2 x16. Check, in this order:

```sh
# under load (start a request first): the trained link, not the idle one
nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max --format=csv
sudo lspci -vv -s "$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | sed 's/^0000//')" | grep -E 'LnkCap|LnkSta'
# the probe's own bursts and a cold-burst sweep, outside the engine
nvcc -O2 -arch=sm_89 -o evals/2026-12-06/pcie-frac-cpu-matrix/probe evals/2026-12-06/pcie-frac-cpu-matrix/probe.cu
evals/2026-12-06/pcie-frac-cpu-matrix/probe_idle_link.sh
```

A width below 16 under load means the slot or riser (a chipset slot, a bifurcated slot, an M.2 drive sharing lanes).
Under WSL2 ([platforms](platforms.md#windows-wsl2)) the driver path differs from native Linux: compare a WSL2 reading only with other WSL2 readings.

## Pool workers

The engine starts physical cores minus the host thread, with SMT siblings left out. Its hybrid rule (P-cores minus one
plus half the E-cores) needs the kernel to report two capacity classes in `/sys/devices/system/cpu/cpu*/cpu_capacity`.
On the reference i9-14900K with SMT on every CPU reports 1024, so the engine treats it as 24 equal cores and starts 23
workers, and `--pool-affinity` has no effect. That pick measured fastest: 8 workers lost 1 to 2% of decode, 4 workers
lost 8 to 10%.

```sh
cat /sys/devices/system/cpu/cpu*/cpu_capacity | sort | uniq -c   # one value: the engine sees no hybrid split
```

## Setting up on another CPU

1. `halocline-bench --hardware`: the RAM read rate and the PCIe link the bench records.
2. `halocline-probe --model PACK.halo`: the CPU expert time by worker count and the fewest workers within 2% of the
   fastest ([probe](probe.md)). Take its `--pool-workers` only when it prints one.
3. One run with `--decode-timing` (a diagnostic flag, off by default). Its line per request splits the window into
   `GPU-reach wait` and the pool's `CPU` time, and counts `CPU experts`, `VRAM hits` and `PCIe` per layer-window. When
   `CPU` is well above `GPU-reach wait`, decode follows your RAM; when it is below, the GPU sets the pace and the CPU
   does not matter.
4. Post the row: `halocline-bench --community` ([community](community.md)). Rows from other CPUs are how the table
   below grows.

## The host table

| CPU | ISA the expert kernels use | RAM read | Status |
|---|---|---|---|
| Intel Core i9-14900K (8P+16E, SMT on) | AVX2 (no AVX-512 on Raptor Lake) | 73.7 GB/s, measured (`halocline-bench --hardware`) | measured: [eval](../evals/2026-12-06/pcie-frac-cpu-matrix/README.md) |
| AMD Ryzen 9 7950X / 7950X3D (Zen 4, two CCDs) | AVX-512 | 72.85 GB/s at DDR5-6000, third-party | expected near the reference; not measured here |

The Zen 4 figure is Chips and Cheese's 7950X with DDR5-6000
([source](https://old.chipsandcheese.com/2022/11/08/amds-zen-4-part-2-memory-subsystem-and-conclusion/)), which also
measured one Zen 4 core reading 57 GB/s from DRAM. If the pool stays bandwidth-bound there as it is on the reference
machine, a 7950X3D should decode near the reference at the same hit rate, need fewer workers to reach its RAM rate, and
gain nothing from the V-cache (the experts in RAM are tens of GiB). That is a prediction from the reference machine's
measurement and a third-party bandwidth figure: a community row replaces it.
