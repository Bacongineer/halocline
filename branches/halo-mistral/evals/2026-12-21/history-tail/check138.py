"""Check both complete history probes, the negative reset control and the greedy run."""
from pathlib import Path
from statistics import median

sizes = list(range(1, 13)) + [15, 16, 31]
for tag in ('cross138', 'tail138'):
    p = Path(tag)
    lease = (p / 'test.lease').read_text()
    assert lease.count('status=0/SUCCESS') == lease.count('released ActiveState=inactive') == 1
    log = (p / 'test/engine.log').read_text().splitlines()
    assert 'prefill=32 batched=1 window=4' in log and sum('124 slots per layer (3596 slots' in x for x in log) == 1
    if tag == 'cross138':
        assert (p / 'test/exit').read_text() == '1\n' and log[-1] == 'history failed at 1287'
        assert 'initial dirty 0' in log and 'non-zero exit status 3' in (p / 'test/log').read_text()
        print('Old engine: expected failure at initial == count - 1. Initial dirty end 0 instead of 31.')
    else:
        assert (p / 'test/exit').read_text() == '0\n' and log[-2:] == ['reset ok', 'history complete']
        assert 'initial dirty 31' in log
        assert [l for l in log if l.startswith('parity ')] == [f'parity {n} kv 0 ik 0' for n in range(32)]
        assert [l for l in log if l.startswith('split ')] == [f'split {n} ok' for n in range(1, 32)]
        print('New engine: dirty end 31. K/V, index, tail, guards and reset passed.')
    samples = [l.split() for l in log if l.startswith('sample ')]
    assert [s[1:5] for s in samples] == [[str(n), str(r), m, str(512//n)] for n in sizes for r in range(5) for m in '0110']
    print(tag, '450 W. Cells, warm per-row and dispatched medians (us), time delta (%)')
    for n in sizes:
        a, b = [[float(s[-1]) for s in samples if int(s[1]) == n and s[2] != '0' and s[3] == m] for m in '01']
        assert len(a) == len(b) == 8 and min(a+b) > 0
        if n >= 4:
            assert max(b) < min(a)
        elif tag == 'cross138':
            assert max(a) < min(b)
        else:
            assert abs(median(b)/median(a) - 1) < 0.01
        print(n, round(median(a), 3), round(median(b), 3), round(100*(median(b)/median(a)-1), 3))
p = Path('windows138')
assert (p / 'identity4/exit').read_text() == '0\n'
assert (p / 'identity4/log').read_text().splitlines() == ['ref: 900 tokens, 3 requests', 'new: 900 tokens, 3 requests', 'GREEDY IDENTICAL']
assert (p / 'identity4.lease').read_text().count('released ActiveState=inactive') == 1
for arm in ('ref', 'new'):
    err, = (p / 'identity4').rglob(arm + '.err')
    assert err.read_text().count('124 slots per layer (3596 slots') == 1
print('Greedy identity: 900/900 tokens with --spec 4, 124 slots per layer.')
