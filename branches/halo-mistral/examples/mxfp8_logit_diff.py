#!/usr/bin/env python3
"""Compare two raw float32 logits files written by `halocline generate --diag-logits FILE`.

    python3 branches/halo-mistral/examples/mxfp8_logit_diff.py BF16.logits MXFP8.logits 262144

Each row is `n_vocab` little-endian float32 values. Row 0 is the prompt's last token, identical in both files; later
rows follow each model's own greedy continuation, so compare only the first row as a strict distribution distance and
report the other rows separately. This is a diagnostic, not the KLD gate: a gate needs a llama.cpp `_logits_` BF16 base.
"""
import math
import struct
import sys


def rows(path: str, n_vocab: int):
    with open(path, "rb") as f:
        while True:
            b = f.read(4 * n_vocab)
            if len(b) < 4 * n_vocab:
                return
            yield struct.unpack(f"<{n_vocab}f", b)


def log_softmax(v):
    m = max(v)
    s = 0.0
    for x in v:
        s += math.exp(x - m)
    ls = math.log(s)
    return [x - m - ls for x in v]


def kl(a, b):
    la, lb = log_softmax(a), log_softmax(b)
    return sum(math.exp(pa) * (pa - pb) for pa, pb in zip(la, lb) if pa > -16.0)


def top1(v):
    return max(range(len(v)), key=v.__getitem__)


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    pa, pb, n_vocab = sys.argv[1], sys.argv[2], int(sys.argv[3])
    ra, rb = rows(pa, n_vocab), rows(pb, n_vocab)
    n = 0
    first = None
    same = 0
    total = 0.0
    for a, b in zip(ra, rb):
        k = kl(a, b)
        total += k
        same += int(top1(a) == top1(b))
        if n == 0:
            first = (k, top1(a), top1(b))
        n += 1
    if n == 0:
        print("no complete rows")
        return 1
    print(f"rows {n}  first-row KL {first[0]:.5f} (top1 {first[1]} vs {first[2]})  "
          f"all-rows mean KL {total / n:.5f}  top-1 agreement {100.0 * same / n:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
