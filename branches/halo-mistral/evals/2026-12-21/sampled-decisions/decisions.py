"""Check the exact FP32 sampler probes and the proposal sequence. Run after the client checks."""
import hashlib
import itertools
import math
from pathlib import Path


def uniform(seed, index):
    mask = 2**32 - 1
    x, y, z, w = index & mask, index >> 32, seed & mask, seed >> 32
    for i in range(10):
        a, b = 0x9E3779B9 * x, 0xBB67AE85 * z
        x, y, z, w = (b >> 32) ^ y ^ i, b & mask, (a >> 32) ^ w, a & mask
    return (x >> 8) / 2**24


reference = None
for arm in ('A1', 'S1', 'B1', 'B2', 'S2', 'A2'):
    path = Path(arm)
    log = (path / 'engine.log').read_text().splitlines()
    lines = [l for l in log if l.startswith(('DRAW ', 'DRAFT '))]
    if reference is None:
        reference = lines
    assert lines == reference
    events = iter(lines)
    produced = []
    draws = proposals = survivors = 0
    windows = (path / 'draft.log').read_text().splitlines()[1:]
    for number, line in enumerate(windows, 1):
        row = line.split()
        width, accepted = map(int, row[1:3])
        offered = []
        for i in range(width - 1):
            tag, j, token, lp, conf = next(events).split()
            assert tag == 'DRAFT' and int(j) == i
            assert math.isclose(math.exp(float.fromhex(lp)), float.fromhex(conf), rel_tol=2e-7)
            assert abs(float.fromhex(conf) - float(row[12+i])) <= 0.000051
            proposals += 1
            offered.append(int(token))
        picks = []
        for i in range(width):
            tag, pos, n, j, seed, counter, token, picked, prob, *entries = next(events).split()
            assert tag == 'DRAW' and int(pos) == 32 + len(produced) and (int(n), int(j)) == (width, i)
            assert int(seed) == 43 and int(counter) == len(produced) + i
            if i:
                assert int(token) == offered[i-1]
            elif produced:
                assert int(token) == produced[-1]
            choices = [(int(k), float.fromhex(v)) for k, v in (e.split(':') for e in entries)]
            assert 1 <= len(choices) <= 32 and len(dict(choices)) == len(choices)
            assert all(0 <= v <= 1 for _, v in choices) and abs(sum(v for _, v in choices) - 1) < 1e-6
            assert dict(choices)[int(picked)] == float.fromhex(prob)
            u = uniform(int(seed), int(counter))
            cdf = itertools.accumulate(v for _, v in choices)
            assert next(k for (k, _), p in zip(choices, cdf) if u < p) == int(picked)
            if number == 21 and i == 2 and arm == 'A1':
                print('window 21 row 2, position', pos, 'counter', counter, 'draft', offered[i], 'pick', picked,
                      'uniform', u, 'choices', choices, 'top gap', choices[0][1]-choices[1][1])
            picks.append(int(picked))
            draws += 1
            survivors += len(entries)
        assert accepted == next((j for j, t in enumerate(offered) if t != picks[j]), len(offered))
        selected = picks[:accepted+1]
        produced.extend(selected[:selected.index(2)+1] if 2 in selected else selected)
    assert next(events, None) is None
    assert produced == [int(l.split()[1]) for l in (path / 'stderr').read_text().splitlines() if l.startswith('T ')]
    print(arm, len(windows), 'windows,', draws, 'draws,', survivors, 'survivor probabilities,', proposals,
          'proposals,', len(produced), 'IDs, trace', hashlib.sha256(('\n'.join(lines)+'\n').encode()).hexdigest())
