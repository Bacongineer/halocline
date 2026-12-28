#!/usr/bin/env python3
"""Flash-Next scheduled prompt reads drain before decode in the real engine.

The prompts exceed the configured 1,024-row prompt budget, so a batch needs two read passes. The protocol shows
BR progress for each slot and BT decode tokens; no BT may arrive before both slots reach their final BR position.
Needs a GPU and a Qwen4exp pack in HALO_QWEN4EXP_PACK (or --model); exits 77 without either.
"""
import argparse
import os
from pathlib import Path
import queue
import subprocess
import threading


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", default=os.environ.get("HALO_QWEN4EXP_PACK", ""))
    args = parser.parse_args()
    if not args.model or not Path(args.model).is_file():
        print("skip: no Flash-Next pack in HALO_QWEN4EXP_PACK or --model")
        return 77

    command = [args.engine, "--serve", "--model", args.model, "--gpu", "0", "--batch", "2",
               "--max-context", "16384", "--kv", "int8", "--prefill", "1024", "--short-read", "0", "--spec", "0"]
    prompts = [" ".join(str(1000 + (i * 37) % 20000) for i in range(1501)) for _ in range(2)]
    reads = [len(p.split()) - 1 for p in prompts]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True, bufsize=1)
    lines = queue.Queue()

    def reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    def next_line() -> str:
        line = lines.get(timeout=1800)
        if line is None:
            raise RuntimeError("engine closed its output")
        return line

    threading.Thread(target=reader, daemon=True).start()
    try:
        assert proc.stdin is not None
        while True:
            line = next_line()
            if line.startswith("READY"):
                break
            if line.startswith("ERR"):
                raise RuntimeError(line)
        for slot, prompt in enumerate(prompts):
            proc.stdin.write(f"BGEN {slot} 1 temperature=0 {prompt}\n")
        proc.stdin.flush()
        reached = [0, 0]
        done = set()
        while len(done) < 2:
            line = next_line()
            if line.startswith("ERR"):
                raise RuntimeError(line)
            fields = line.split()
            if fields[0] == "BR":
                reached[int(fields[1])] = int(fields[2])
            elif fields[0] == "BT":
                if any(reached[i] < reads[i] for i in (0, 1)):
                    raise AssertionError(f"BT before all scheduled reads finished: reached={reached} reads={reads}")
            elif fields[0] == "BDONE":
                done.add(int(fields[1]))
        if sorted(done) != [0, 1] or any(reached[i] < reads[i] for i in (0, 1)):
            raise AssertionError(f"incomplete read or completion: reached={reached} done={sorted(done)}")
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        if proc.wait(timeout=180) != 0:
            raise RuntimeError("engine did not exit cleanly after QUIT")
        print("PASS: Flash-Next drains scheduled prompt reads before decode")
        return 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stdin:
            proc.stdin.close()
        if proc.stdout:
            proc.stdout.close()


if __name__ == "__main__":
    raise SystemExit(main())
