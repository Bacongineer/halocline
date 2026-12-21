"""Check a forced solo run against the same prompt with the policy and no draft log."""

import argparse
import math
from pathlib import Path


def fields(path, tag):
    return [line.split()[1:] for line in path.read_text().splitlines() if line.startswith(tag + " ")]


def check(reference, candidate, log, width):
    ref, = fields(reference, "DONE")
    done, = fields(candidate, "DONE")
    tokens = fields(candidate, "T")
    if not tokens or tokens != fields(reference, "T") or ref[:2] != done[:2] or len(tokens) != int(done[0]):
        raise ValueError("greedy tokens or token counts differ")
    if ref[4] != done[4] or done[4] not in ("length", "stop"):
        raise ValueError("expected matching completed generations")
    if fields(log, "R") != [["temp=0", "S=4"]]:
        raise ValueError("expected one greedy request with --spec 4")
    rows = fields(log, "W")
    accepted = offered = restores = 0
    for i, row in enumerate(rows):
        t, a, lookup = map(int, row[:3])
        requested, drawn = map(int, row[7:9])
        decode, draft = map(float, row[9:11])
        if lookup or len(row) != 11 + drawn or not 0 <= a < t:
            raise ValueError(f"invalid window {i}: {row}")
        if not all(math.isfinite(x) and x >= 0 for x in (decode, draft)):
            raise ValueError(f"invalid restore times at window {i}")
        if i:
            if requested != width - 1 or not 1 <= t <= drawn + 1 <= width:
                raise ValueError(f"wrong draft counts at window {i}")
            offered += t - 1
            accepted += a
        elif requested or drawn or a != t - 1:
            raise ValueError("the first window must consume the prompt without drafts")
        # Only the last window can emit fewer picks than the engine accepted.
        before = i + accepted - (a if i else 0)
        if before >= len(tokens) or (i == len(rows) - 1 and i + 1 + accepted < len(tokens)):
            raise ValueError("window coverage differs from the token stream")
        # With MTP on, draft_begin settles each nonterminal window before the next decode.
        rejected = i + 1 < len(rows) and a < t - 1
        if decode or (draft > 0) != rejected:
            raise ValueError(f"restore attributed to the wrong window: {i}")
        restores += rejected
    if not rows or (accepted, offered) != tuple(map(int, done[5:7])):
        raise ValueError("draft counts differ from DONE")
    if width > 1 and not restores:
        raise ValueError("no rejection exercised the restore path")
    print(f"{len(tokens)} identical tokens, {len(rows)} windows, {accepted}/{offered} drafts, {restores} restores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("width", type=int, choices=range(1, 5))
    args = parser.parse_args()
    check(args.reference, args.candidate, args.log, args.width)
