"""Replay the solo policy on an archived integrated Mistral comparison. No GPU or model load."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tarfile
import tempfile

source = r'''
#include "halo/spec/draft_policy.hpp"
#include <iostream>
int main() {
    halo::spec::DraftPolicy policy(4);
    int width, accepted, n;
    double cost;
    bool first = true;
    while (std::cin >> width >> accepted >> n >> cost) {
        float p[3]{};
        if (n < 0 || n > 3) return 1;
        for (int i = 0; i < n; ++i) if (!(std::cin >> p[i])) return 1;
        std::cout << (first ? 1 : policy.window(p, n)) << '\n';
        if (!first) policy.observe_window(p, width, accepted, cost);
        first = false;
    }
    return !std::cin.eof();
}
'''


def read(t, name):
    return t.extractfile(name).read().decode()


def rows(t, arm):
    key, = [s[:-len('draft.log')] for s in t.getnames() if s.endswith(arm + '/draft.log')]
    data = json.loads(read(t, key + 'result.json'))
    row, = data['results']
    assert data['engine_info']['lookup'] == '0' and data['engine_info']['spec'] == '4'
    assert data['power_limit'] == '450 W' and row['test'] == 'tg conv' and row['finish'] == 'stop'
    lines = read(t, key + 'draft.log').splitlines()
    assert lines.pop(0) == 'R temp=0.6 S=4' and len(lines) == row['windows'] > 0
    events = []
    suffix = []
    for line in lines:
        tag, width, accepted, lookup, pre, verify, post, prev, asked, drawn, dec_restore, draft_restore, *p = line.split()
        w, a, n = int(width), int(accepted), int(drawn)
        assert tag == 'W' and lookup in ('0', '1') and 0 <= a < w <= 4
        assert n == int(asked) == (min(3, max(2, events[-1][0])) if events else 0)
        if lookup == '1':
            assert not p and w > 1
            suffix.append(len(events))
        else:
            assert w <= n + 1 and n == len(p) and all(0 <= float(x) <= 1 for x in p)
        events.append((w, a, tuple(p), float(pre) + float(verify) + float(post)))
    assert sum(w - 1 for w, *_ in events) == row['drafted']
    assert sum(a for _, a, *_ in events) == row['accepted']
    assert len(events) + row['accepted'] == row['tokens'] + 1
    print(arm, 'windows/accepted/offered/hits/lookups/ms_per_window:', *(row[k] for k in (
        'windows', 'accepted', 'drafted', 'hits', 'lookups', 'ms_per_window')))
    print(arm, 'reported lookup=0, first suffix window/count/accepted/offered:', suffix[0] + 1, len(suffix),
          sum(events[i][1] for i in suffix), sum(events[i][0] - 1 for i in suffix))
    return events, suffix[0]


def replay(exe, rows, times):
    text = ''.join(f"{w} {a} {len(p)} {cost} {' '.join(p)}\n" for (w, a, p, _), (*_, cost) in zip(rows, times, strict=True))
    chosen = list(map(int, subprocess.check_output([exe], input=text, text=True).split()))
    assert len(chosen) == len(rows)
    return chosen


def compare(root, archive):
    print('archive', archive.name, sha256(archive.read_bytes()).hexdigest())
    with tarfile.open(archive) as t:
        runs = {k: rows(t, k) for k in ('A1', 'B1', 'B2', 'A2')}
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / 'policy'
        unit = root / 'src/spec/draft_policy.cpp'
        print('policy', sha256(unit.read_bytes()).hexdigest())
        subprocess.run(['c++', '-std=c++20', '-Wall', '-Wextra', '-Werror', '-O2', '-I', root / 'include', unit,
                        '-x', 'c++', '-', '-o', exe], input=source, text=True, check=True)
        for k, (events, end) in runs.items():
            out = replay(exe, events[:end], events[:end])
            diff = [i + 1 for i, (w, row) in enumerate(zip(out, events)) if w != row[0]]
            print(k, 'mismatches before first suffix selection (one-based):', diff)
        for l, r in combinations(runs, 2):
            (x, nx), (y, ny) = runs[l], runs[r]
            i = next((i for i, (a, b) in enumerate(zip(x, y)) if a[:3] != b[:3]), None)
            if i is None:
                assert len(x) == len(y)
                print(l, r, 'all widths, acceptance counts and logged confidence values match:', len(x))
                continue
            assert i < min(nx, ny) and x[i][2] == y[i][2] and x[i][0] != y[i][0]
            left, right = x[:i + 1], y[:i + 1]
            a, b = replay(exe, left, left), replay(exe, left, right)
            assert a == [e[0] for e in left] and b == [e[0] for e in right]
            print(l, r, 'first differing window', i + 1, 'confidence', *x[i][2], 'widths', a[-1], b[-1],
                  'prior mean cost ms excluding initial window', *(round(mean(e[3] for e in arm[1:i]), 4) for arm in (left, right)))


if __name__ == '__main__':
    compare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
