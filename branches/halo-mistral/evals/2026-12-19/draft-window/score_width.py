"""Read raw native transcripts and window logs. Print one row per request and one comparison per ABBA block."""
import collections
import hashlib
import math
from pathlib import Path
import re
import statistics
import sys


def parse(prefix, width):
    lines = prefix.with_suffix('.out').read_text().splitlines()
    assert 'READY 8192 stop' in lines and sum(line.startswith('READY ') for line in lines) == 1
    assert any(f'spec={0 if width < 0 else 4} ' in s and 'context=8192' in s for s in lines)
    assert any('kv=bf16' in s and ('drafter=mtp' in s) == (width >= 0) for s in lines)
    err = prefix.with_suffix('.err').read_text()
    (slots, total), = re.findall(r'expert cache: (\d+) slots per layer \((\d+) slots', err)
    assert int(slots) * (28 if width < 0 else 29) == int(total)
    log = prefix.with_suffix('.log')
    if width >= 0:
        before, *groups = log.read_text().split('R temp=0 S=4\n')
        assert not before and len(groups) == 3
    else:
        assert not log.exists()
        groups = ['', '', '']
    rows = []
    tokens = []
    for line in lines:
        assert not line.startswith('ERR')
        if line.startswith('T '):
            tag, token = line.split()
            assert 0 <= int(token) < 262144
            tokens.append(int(token))
        if not line.startswith('DONE '):
            continue
        k = len(rows)
        fields = line.split()
        assert len(fields) == 16 and int(fields[1]) == len(tokens) > 0
        assert int(fields[2]) == int(fields[14]) == [18, 30, 16][k] and fields[8] == '0'
        assert (fields[5] == 'length' and len(tokens) == 48) or (fields[5] == 'stop' and tokens[-1] == 2)
        assert 2 not in tokens[:-1] and math.isfinite(float(fields[4])) and float(fields[4]) > 0
        hist = collections.Counter()
        accepted = offered = requested = drawn = rejected = lookups = 0
        restore = 0.0
        windows = groups[k].splitlines()
        assert bool(windows) == (width >= 0)
        for i, window in enumerate(windows):
            tag, t, a, lookup, lead, run, tail, draft, ask, got, dec, nxt, *prob = window.split()
            t, a, ask, got = map(int, (t, a, ask, got))
            assert tag == 'W' and lookup in ('0', '1') and 0 <= a < t <= 4 and 0 <= got <= ask <= 3
            if lookup == '1':
                assert width == 0 and i and t > 1 and not prob
                lookups += 1
            else:
                assert len(prob) == got and t <= got + 1
            assert all(0 <= float(x) < math.inf for x in [lead, run, tail, draft, dec, nxt, *prob])
            assert all(float(x) <= 1 for x in prob)
            expected = (width - 1 if width else min(3, max(2, prev))) if i else 0
            assert ask == expected and got <= ask and (not width or t <= width)
            # This short study has ample context and an active four-row MTP head.
            if i and width and (got != expected or t != width):
                raise ValueError(f'{prefix}: forced width {width} not exercised at window {i}')
            assert i + accepted < len(tokens)
            assert float(dec) == 0
            reject = a + 1 < t and i + 1 < len(windows)
            assert (float(nxt) > 0) == reject
            prev = t
            hist[t] += 1
            requested += ask
            drawn += got
            accepted += a
            offered += t - 1
            rejected += reject
            restore += float(nxt)
        assert (accepted, offered) == tuple(map(int, fields[6:8]))
        assert not windows or len(windows) + accepted >= len(tokens)
        digest = hashlib.sha256(','.join(map(str, tokens)).encode()).hexdigest()
        ms = float(fields[4]) / len(tokens)
        name = ['prose', 'json', 'repeat'][k]
        print(prefix.name, width, name, slots, len(tokens), fields[5], fields[4], f'{ms:.5f}',
              *(hist[i] for i in range(1, 5)), lookups, requested, drawn, accepted, offered, rejected, f'{restore:.6f}', digest)
        rows.append((slots, digest, fields[5], ms))
        tokens = []
    assert len(rows) == 3 and not tokens
    return rows


def score(root, order):
    print('arm width prompt slots tokens finish decode_ms ms/token T1 T2 T3 T4 lookups requested drawn accepted offered restores restore_ms ids_sha256')
    arms = [parse(root / str(i), w) for i, w in enumerate(order)]
    if order[0] == -1:
        if any(row[1:3] != ref[1:3] for row, ref in zip(arms[1], arms[0], strict=True)):
            raise ValueError('greedy output differs from the no-MTP control')
        arms = arms[1:]
        order = order[1:]
    assert len(arms) == 8
    for idx, name in enumerate(['prose', 'json', 'repeat']):
        if len({a[idx][:3] for a in arms}) != 1:
            raise ValueError(f'{name}: placement or greedy output differs')
        for start in [0, 4]:
            block = arms[start:start + 4]
            assert order[start:start + 4] == [0, order[start + 1], order[start + 1], 0]
            a, b, c, d = [row[idx][3] for row in block]
            control = statistics.mean([a, d])
            forced = statistics.mean([b, c])
            print('ABBA', name, order[start + 1], 'same',
                  *(f'{v:.4f}' for v in [a, b, c, d, control, forced, 100 * (forced / control - 1)]))
    return arms


if __name__ == '__main__':
    orders = {'low': [-1, 0, 1, 1, 0, 0, 2, 2, 0], 'high': [0, 3, 3, 0, 0, 4, 4, 0]}
    score(Path(sys.argv[1]), orders[sys.argv[2]])
