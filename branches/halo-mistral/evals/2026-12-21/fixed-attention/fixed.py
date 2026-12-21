"""Run in the unpacked fixed-window record."""
import ast
import json
from pathlib import Path
import re
from statistics import mean

job = json.loads(Path('job.json').read_text())
arms = ['A1', 'B1', 'B2', 'A2']
assert job['parts'] == [arms]
lease = Path('A1.lease').read_text()
assert 'status=0/SUCCESS' in lease and lease.count('released ActiveState=inactive') == 1
assert lease.count('Gen1 x16') == 4 and set(re.findall(r'^NRestarts=(\d+)', lease, re.M)) == {'0'}
rows = []
streams = []
last = 0
for arm in arms:
    cmd = job['commands'][arm]['argv']
    assert cmd[4:7] == [job['pair']['BENCH'], '--engine', job['pair']['REF' if arm[0] == 'A' else 'NEW']]
    assert cmd[-4:] == ['--spec', '4', '--draft-window', '4'] and cmd[cmd.index('--seed') + 1] == '43'
    assert Path(arm, 'exit').read_text().strip() == '0'
    host, = re.findall(r'^host (\{.*?\}) (\{.*?\})$', Path(arm, 'log').read_text(), re.M)
    start, end = map(ast.literal_eval, host)
    assert last < start['time'] < end['time'] and start['available_kib'] >= 52 * 1048576
    last = end['time']
    result = json.loads(Path(arm, 'result.json').read_text())
    assert result['power_limit'] == '450 W' and result['model'] == job['model']['path']
    info = result['engine_info']
    assert info['spec'] == '4' and info['context'] == '8192' and info['kv'] == 'bf16'
    row, = result['results']
    assert row['test'] == 'tg conv' and row['finish'] == 'stop'
    engine = Path(arm, 'engine.log').read_text()
    assert 'expert cache: 124 slots per layer (3596 slots, 11.19 GiB)' in engine
    prompt, = re.findall(r'prompt 33 tokens = 0 reused \+ 33 read in (\d+) ms', engine)
    assert f"{row['tokens']} generated in " in engine
    assert f"({row['hits']} hits / {row['lookups']} lookups)" in engine
    lines = Path(arm, 'draft.log').read_text().splitlines()
    assert lines.pop(0) == 'R temp=0.6 S=4' and len(lines) == row['windows'] > 1
    w = [line.split() for line in lines]
    for i, x in enumerate(w):
        assert x[0] == 'W' and x[3] == '0' and 0 <= int(x[2]) < int(x[1])
        assert (int(x[1]), int(x[8]), int(x[9]), len(x)) == ((4, 3, 3, 15) if i else (1, 0, 0, 12))
    assert sum(int(x[2]) for x in w) == row['accepted'] and row['drafted'] == 3 * (len(w) - 1)
    assert abs(row['decode_ms'] / len(w) - row['ms_per_window']) < 0.001
    rows.append(row)
    streams.append([x[1:4] + x[8:10] + x[12:] for x in w])
    print(arm, 'prompt ms', prompt, 'host swap-in pages', end['pswpin'] - start['pswpin'],
          'verify mean ms', round(mean(float(x[5]) for x in w), 5), 'first window ms', w[0][5])
    print(arm, {k: row[k] for k in ('finish', 'tokens', 'windows', 'drafted', 'accepted', 'hits', 'lookups',
                                  'ms_per_window', 'passes_per_s')})
for key in ('tokens', 'windows', 'drafted', 'accepted', 'hits', 'lookups'):
    assert len({r[key] for r in rows}) == 1, key
for key in ('ms_per_window', 'passes_per_s'):
    a, b, c, d = [r[key] for r in rows]
    print(key, 'control mean, candidate mean, control span', *(round(v, 5) for v in ((a+d)/2, (b+c)/2, abs(d-a))))
print('identical per-window counts:', all([x[:5] for x in s] == [x[:5] for x in streams[0]] for s in streams))
print('windows with different logged confidence vectors:', sum(any(x[5:] != group[0][5:] for x in group) for group in zip(*streams)))
