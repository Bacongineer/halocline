"""Run from the checkout root with an isolated GPU: python3 steps.py ENGINE PACK NEW_DIRECTORY."""

from pathlib import Path
import subprocess
import sys


def run(engine, pack, output, label, requests):
    cmd = [engine, "--model", pack, "--serve", "--max-context", "8192", "--expert-cache", "500", "--spec", "0",
           "--conversation-cache-mib", "1024", "--conversation-cache-slots", "1", "--conversation-cache-min-tokens", "1"]
    with (output / (label + ".err")).open("x") as err, (output / (label + ".out")).open("x") as out:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True) as proc:
            def send(line):
                proc.stdin.write(line + "\n")
                proc.stdin.flush()

            pending = iter(requests)
            for line in proc.stdout:
                out.write(line)
                if line.startswith("ERR"):
                    raise RuntimeError(line)
                if line.startswith(("READY ", "DONE ")):
                    request = next(pending, None)
                    if request is None:
                        send("QUIT")
                        break
                    ids, limit, stop = request
                    count = 0
                    send(f"GEN {limit} temperature=0 seed=43 {','.join(ids)}")
                elif line.startswith("T "):
                    count += 1
                    if count == stop:
                        send("STOP")
            if proc.wait(timeout=30):
                raise RuntimeError(f"engine failed: see {label}.err")


def read(output, label):
    tokens, replies, done, cache = [], [], [], []
    for line in (output / (label + ".out")).read_text().splitlines():
        if line.startswith("T "):
            tokens.append(line.split()[1])
        elif line.startswith("DONE "):
            fields = line.split()
            if len(fields) != 16 or not tokens or len(tokens) != int(fields[1]) or fields[6:8] != ["0", "0"]:
                raise ValueError(line)
            if int(fields[14]) != int(fields[2]) - int(fields[8]):
                raise ValueError(line)
            done.append((fields[5], int(fields[8])))
            replies.append(tokens)
            tokens = []
        elif line.startswith("CONV "):
            cache.append((len(done), dict(field.split("=") for field in line.split()[1:])))
    if tokens:
        raise ValueError("unfinished reply")
    return replies, done, cache


def check(output):
    first, first_done, _ = read(output, "first")
    fresh, fresh_done, _ = read(output, "fresh")
    replies, done, cache = read(output, "switch")
    if first_done != [("length", 0)] or fresh_done != [("length", 0)] or len(fresh[0]) != 32:
        raise ValueError("invalid fresh controls")
    if done != [("length", 0), ("length", 0), ("length", 113), ("cancel", 34),
                ("length", 0), ("length", 0), ("length", 113)]:
        raise ValueError(f"wrong finish or reuse: {done}")
    if not (first[0] == replies[0] == replies[5] and fresh[0] == replies[2] == replies[6]):
        raise ValueError("greedy continuation differs")
    # Each CONV precedes its request's DONE. The final live reuse must emit no restore.
    events = [(i, int(c.get("restored", -1)), int(c["evictions"])) for i, c in cache]
    if events != [(1, -1, 0), (2, -1, 0), (2, 113, 0), (3, -1, 0),
                  (3, 34, 0), (4, -1, 1), (5, -1, 2)]:
        raise ValueError(f"wrong RAM events by request: {events}")
    if any(int(c["parked"]) != 1 for _, c in cache):
        raise ValueError("expected one parked conversation")
    if [int(c["bytes"]) for _, c in cache[:2]] != [64492832, 63847208]:
        raise ValueError("check the cache accounting and ABI against run-record.txt")
    print("Fresh, parked and live continuations match. Cancellation, eviction and byte checks passed.")


if __name__ == "__main__":
    engine, pack, directory = sys.argv[1:]
    output = Path(directory)
    output.mkdir()
    a, b, c = [Path(f"data/bench/{key}.ids").read_text().strip().split(",") for key in ("struct", "conv", "prose")]
    b, c = b[3:], c[4:]
    run(engine, pack, output, "first", [(a, 16, 0)])
    extension = a + read(output, "first")[0][0] + ["440", "481", "923"]
    run(engine, pack, output, "fresh", [(extension, 32, 0)])
    run(engine, pack, output, "switch", [(a, 16, 0), (b, 16, 0), (extension, 32, 0), (b, 64, 4),
                                        (c, 16, 0), (a, 16, 0), (extension, 32, 0)])
    check(output)
