"""Run in the extracted record. Compare the complete engine replies and draft events."""
from pathlib import Path
import ast
import hashlib
import json
import re
from statistics import mean

job = json.loads(Path('job.json').read_text())
order = ['A1', 'S1', 'B1', 'B2', 'S2', 'A2']
assert job['parts'] == [order]
lease = Path('A1.lease').read_text()
assert lease.count('status=0/SUCCESS') == lease.count('released ActiveState=inactive') == 1
assert re.findall(r'^([ASB][12]) 0 ', lease, re.M) == order and lease.count('Gen1 x16') == len(order)
assert set(re.findall(r'^NRestarts=(\d+)', lease, re.M)) == {'0'}
print('450 W. A upstream, S upstream with a barrier, B shared tiles.')
print('arm tokens distinct windows accepted offered hits lookups ms/window passes/s host major faults ID digest')
replies, events, times = {}, {}, {}
for k in order:
    root = Path(k)
    assert (root / 'exit').read_text().strip() == '0'
    cmd = job['commands'][k]['argv']
    assert cmd[4:7] == [job['pair']['BENCH'], '--engine', job['pair'][{'A':'REF', 'B':'NEW', 'S':'SYNC'}[k[0]]]]
    assert cmd[cmd.index('--seed') + 1] == '43' and cmd[cmd.index('--') + 1:] == [
        '--max-context', '8192', '--expert-cache', '500', '--spec', '4', '--draft-window', '4']
    assert (root / 'engine.log').read_text().count('124 slots per layer (3596 slots') == 1
    report = json.loads((root / 'result.json').read_text())
    row, = report['results']
    assert report['power_limit'] == '450 W' and report['engine_info']['kv'] == 'bf16'
    assert row['test'] == 'tg conv' and row['finish'] == 'stop'
    log = (root / 'stderr').read_text().splitlines()
    i, = [i for i, line in enumerate(log) if line.startswith('DONE ')]
    done = log[i].split()
    ids = log[i - row['tokens']:i]
    assert len(ids) == row['tokens'] == int(done[1]) and done[2] == '33'
    assert all(re.fullmatch(r'T [0-9]+', line) for line in ids) and ids[-1] == 'T 2' and 'T 2' not in ids[:-1]
    assert ids == [l for l in log if l.startswith('T ')] and not any(l.startswith('ERR') for l in log)
    assert done[5] == 'stop' and done[8] == '0' and done[14] == '33'
    assert [int(done[x]) for x in (6, 7, 9, 10)] == [row[x] for x in ('accepted', 'drafted', 'hits', 'lookups')]
    assert abs(float(done[4]) / row['windows'] - row['ms_per_window']) < 0.001
    assert abs(1000 * row['windows'] / float(done[4]) - row['passes_per_s']) < 0.001
    lines = (root / 'draft.log').read_text().splitlines()
    assert lines.pop(0) == 'R temp=0.6 S=4' and len(lines) == row['windows'] > 0
    windows = []
    for j, line in enumerate(lines):
        v = line.split()
        n = 3 if j else 0
        assert len(v) == 12 + n and v[:2] == ['W', str(n + 1)] and v[3] == '0'
        assert 0 <= int(v[2]) <= n and v[8:10] == [str(n)] * 2
        windows.append(v[1:4] + v[8:10] + v[12:])
    assert sum(int(v[1]) for v in windows) == row['accepted']
    assert sum(int(v[0]) - 1 for v in windows) == row['drafted']
    host, = re.findall(r'^host (\{.*?\}) (\{.*?\})$', (root / 'log').read_text(), re.M)
    before, after = map(ast.literal_eval, host)
    replies[k], events[k], times[k] = ids, windows, row['ms_per_window']
    print(k, len(ids), len(set(ids)), len(windows), row['accepted'], row['drafted'], row['hits'], row['lookups'],
          times[k], row['passes_per_s'], after['pgmajfault'] - before['pgmajfault'],
          hashlib.sha256(('\n'.join(ids) + '\n').encode()).hexdigest())
assert all(replies[k] == replies['A1'] and events[k] == events['A1'] for k in order)
print('All IDs, window widths, acceptance counts, suffix flags and logged confidences match.')
for label in 'AS':
    a, b = [[times[x + str(i)] for i in (1, 2)] for x in (label, 'B')]
    print(label, 'and B means', round(mean(a), 5), round(mean(b), 5), 'B minus control (%)',
          round(100 * (mean(b) / mean(a) - 1), 3), 'both B faster than both controls', max(b) < min(a))
