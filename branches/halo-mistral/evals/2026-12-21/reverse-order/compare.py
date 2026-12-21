"""Run in the extracted reverse-order archive. Pass the original raw.tar.gz as the argument."""
import ast
import json
import re
import sys
import tarfile
from pathlib import Path
from statistics import mean

job = json.loads(Path('job.json').read_text())
assert job['tag'] in ('reverse145', 'reverse139')
width = 4 if job['tag'] == 'reverse145' else 1
order = ['B1', 'A1', 'A2', 'B2']
assert job['parts'] == [order]
lease = Path('B1.lease').read_text()
assert lease.count('status=0/SUCCESS') == lease.count('released ActiveState=inactive') == 1
assert re.findall(r'^([AB][12]) 0 ', lease, re.M) == order and lease.count('Gen1 x16') == 4
assert set(re.findall(r'^NRestarts=(\d+)', lease, re.M)) == {'0'}


def windows(log, result):
    info = result['engine_info']
    assert info['spec'] == ('4' if width == 4 else '0') and info['context'] == '8192' and info['kv'] == 'bf16'
    assert result['model'] == job['model']['path'] and result['power_limit'] == '450 W'
    row, = result['results']
    lines = log.splitlines()
    assert lines.pop(0) == f'R temp=0.6 S={width}' and len(lines) == row['windows'] > 1
    events = []
    for i, line in enumerate(lines):
        fields = line.split()
        n = width - 1 if i else 0
        assert fields[:2] == ['W', str(n + 1)] and fields[3] == '0' and fields[8:10] == [str(n)] * 2
        assert 0 <= int(fields[2]) <= n and len(fields) == 12 + n
        events.append(fields[1:4] + fields[8:10] + fields[12:])
    assert row['test'] == 'tg conv' and row['finish'] == 'stop' and row['tokens'] > 0
    assert sum(int(e[1]) for e in events) == row['accepted']
    assert sum(int(e[0]) - 1 for e in events) == row['drafted']
    assert abs(row['decode_ms'] / len(lines) - row['ms_per_window']) < 0.001
    assert abs(1000 * len(lines) / row['decode_ms'] - row['passes_per_s']) < 0.002
    return row, events


def report(label, values):
    a, b = [[values[k + str(i)] for i in (1, 2)] for k in 'AB']
    print(label, 'ms/window A1 A2 B1 B2', *a, *b, 'means', round(mean(a), 5), round(mean(b), 5),
          'B minus A (%)', round(100 * (mean(b) / mean(a) - 1), 3), 'control span', round(abs(a[1] - a[0]), 5),
          'both B faster than both A', max(b) < min(a))


before, after = {}, {}
mismatches = []
last = 0
reference = None
with tarfile.open(sys.argv[1]) as previous:
    old = json.load(previous.extractfile('job.json'))
    assert old['parts'][-1] == ['A1', 'B1', 'B2', 'A2']
    assert all(old[field] == job[field] for field in ('root', 'pair', 'model'))
    assert all(old['pins'][p] == h for p, h in job['pins'].items())
    for arm in order:
        cmd = job['commands'][arm]['argv']
        dest = cmd[3]
        assert cmd[cmd.index('--logs') + 1] == dest and cmd.count(dest) == 2
        assert [old['commands'][arm]['argv'][3] if v == dest else v for v in cmd] == old['commands'][arm]['argv']
        assert cmd[6] == job['pair']['REF' if arm[0] == 'A' else 'NEW']
        assert Path(arm, 'exit').read_text().strip() == '0'
        host, = re.findall(r'^host (\{.*?\}) (\{.*?\})$', Path(arm, 'log').read_text(), re.M)
        start, end = map(ast.literal_eval, host)
        assert last < start['time'] < end['time'] and start['available_kib'] >= 52 * 1048576
        last = end['time']
        prior, old_events = windows(previous.extractfile(arm + '/draft.log').read().decode(),
                                    json.load(previous.extractfile(arm + '/result.json')))
        row, events = windows(Path(arm, 'draft.log').read_text(), json.loads(Path(arm, 'result.json').read_text()))
        counts = ('tokens', 'windows', 'drafted', 'accepted', 'hits', 'lookups')
        if reference is None:
            reference = old_events, [prior[k] for k in counts]
            print('earlier ABBA:', counts, reference[1])
        assert prior['tokens'] == 568 and (old_events, [prior[k] for k in counts]) == reference
        actual = [row[k] for k in counts]
        print(arm, actual)
        if (events, actual) != reference:
            mismatches.append(arm)
            for index, (expected, observed) in enumerate(zip(old_events, events), 1):
                if expected != observed:
                    print(arm, 'first different record', index, 'prior', expected, 'new', observed)
                    break
        engine = Path(arm, 'engine.log').read_text()
        prompt, = re.findall(r'prompt 33 tokens = 0 reused \+ 33 read in (\d+) ms', engine)
        slot, = re.findall(r'expert cache: (\d+) slots per layer', engine)
        assert int(slot) == (124 if width == 4 else 130)
        assert f"({row['hits']} hits / {row['lookups']} lookups)" in engine
        assert f"{row['tokens']} generated in " in engine
        print(arm, 'prompt ms', prompt, 'ms/window', row['ms_per_window'], 'passes/s', row['passes_per_s'], 'host counters',
              {k: end[k] - start[k] for k in ('pswpin', 'pswpout', 'pgscan_direct', 'pgmajfault')})
        before[arm] = prior['ms_per_window']
        after[arm] = row['ms_per_window']
report('ABBA', before)
if mismatches:
    sys.exit('BAAB not comparable: different work in ' + ', '.join(mismatches))
report('BAAB', after)
