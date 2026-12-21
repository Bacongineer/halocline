"""Check all CUPTI intervals and the corresponding client replies in the extracted record."""
import ast
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

job = json.loads(Path('job.json').read_text())
order = ['A1', 'B1', 'B2', 'A2']
assert job['parts'] == [order]
lease = Path('A1.lease').read_text()
assert lease.count('status=0/SUCCESS') == lease.count('released ActiveState=inactive') == 1
assert re.findall(r'^([AB][12]) 0 ', lease, re.M) == order and lease.count('Gen1 x16') == 4
assert set(re.findall(r'^NRestarts=(\d+)', lease, re.M)) == {'0'}
values, replies, copies = {}, [], []
print('450 W, --spec 0. Times in ms per window. W1/W2 are sums over 28 layers each.')
print('arm client passes/s trace-wall union W1 W2 other-kernels expert-H2D other-copies memset gaps W1+W2 share-% host-major-faults')
for key in order:
    p = Path(key)
    cmd = job['commands'][key]['argv']
    assert cmd[4:7] == [job['pair']['BENCH'], '--engine', job['pair']['REF' if key[0] == 'A' else 'NEW']]
    assert cmd[cmd.index('--') + 1:] == ['--max-context', '8192', '--expert-cache', '500', '--spec', '0']
    assert cmd[cmd.index('--seed') + 1] == '43' and (p / 'exit').read_text() == '0\n'
    report = json.loads((p / 'result.json').read_text())
    r, = report['results']
    assert report['power_limit'] == '450 W' and report['engine_info']['spec'] == '0'
    assert r['finish'] == 'stop' and r['tokens'] == r['windows'] == 568
    assert (r['hits'], r['lookups']) == (135304, 159040)
    lines = (p / 'stderr').read_text().splitlines()
    i, = [j for j, x in enumerate(lines) if x.startswith('DONE ')]
    ids = lines[i-568:i]
    assert ids == [x for x in lines if x.startswith('T ')] and all(re.fullmatch(r'T \d+', x) for x in ids)
    assert ids[-1] == 'T 2' and 'T 2' not in ids[:-1] and not any(x.startswith('ERR') for x in lines)
    done = lines[i].split()
    assert done[:3] == ['DONE', '568', '33'] and done[5:11] == ['stop', '0', '0', '0', '135304', '159040']
    replies.append(ids)
    engine = (p / 'engine.log').read_text()
    assert engine.count('130 slots per layer (3640 slots') == 1
    windows = [list(map(int, line.split()[1:])) for line in engine.splitlines() if line.startswith('PHASE ')]
    assert len(windows) == 568 and all(len(w) == 16 and w[2] == w[4] == 28 and w[14:] == [0, 0] for w in windows)
    assert all(w[0] >= w[1] > 0 and all(v >= 0 for v in w) and w[1] <= sum(w[3::2]) for w in windows)
    records = sum(sum(w[2::2]) for w in windows)
    assert [l for l in engine.splitlines() if l.startswith('COVER ')] == [f'COVER 568 {records} 0 0 0']
    copies.append([w[8] for w in windows])
    assert sum(copies[-1]) == r['lookups'] - r['hits']
    wall, busy, a, b, other, h2d, small, clear = [mean(col) / 1e6 for col in zip(*([w[0]] + w[1:14:2] for w in windows))]
    host, = re.findall(r'^host (\{.*?\}) (\{.*?\})$', (p / 'log').read_text(), re.M)
    first, last = map(ast.literal_eval, host)
    values[key] = [r['ms_per_window'], r['passes_per_s'], wall, busy, a, b, other, h2d, small, clear,
                   wall - busy, a + b, 100 * (a + b) / wall]
    print(key, *(f'{v:.6f}' for v in values[key]), last['pgmajfault'] - first['pgmajfault'])
assert all(x == copies[0] for x in copies) and all(ids == replies[0] for ids in replies)
print('IDs', hashlib.sha256(('\n'.join(replies[0]) + '\n').encode()).hexdigest())
print('expert copies per arm', sum(copies[0]), 'bytes', sum(copies[0]) * 3342336)
a, b = [[mean(pair) for pair in zip(values[k+'1'], values[k+'2'])] for k in 'AB']
for label, v in [('A', a), ('B', b), ('B-A', [y-x for x, y in zip(a, b)])]:
    print(label, *(f'{x:.6f}' for x in v))
print('Combined W1 and W2 reduction (%)', round(100 * (1-b[11]/a[11]), 3))
