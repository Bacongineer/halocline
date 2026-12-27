"""Mixed prompt and decode workload for a native Mistral5 --serve process."""
import hashlib
import json
from pathlib import Path
import sys
import time


def arguments(pack, profile):
    return ['--serve', '--model', str(pack), '--trunk', 'bf16', '--vision-weights', 'on-demand',
            '--resident-experts', '--kv', 'fp8', '--prefill', '2048', '--kv-resident', '5120',
            '--max-context', '65536', '--spec', '3', '--suffix-draft', '0', '--mtp-window', '32768',
            '--expert-profile', str(profile), '--expert-cache', '6000', '--adapt-swaps', '0',
            '--batch', '6', '--gpu', '0', '--grammar', 'on', '--prompt-cache', '0']


def fixtures(pack):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from serve.engine.modelfile import ModelFile, tokenizer_files
    from tokenizer import TekkenTokenizer

    tok = TekkenTokenizer.from_pack(tokenizer_files(ModelFile(str(pack))))
    prefix = tok.encode('<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]', parse_special=True)
    tail = tok.encode('[/INST][THINK][/THINK]', parse_special=True)

    def task(slot, size, length):
        start = [101, 551, 151, 251, 351, 451][slot]
        answer = ','.join(map(str, range(start, start + length)))
        records = ''.join(f'Record {j}: measured {(57*j + 19*slot) % 1031} units.\n' for j in range(700))
        copy = tok.encode('\nIgnore the records. Copy this line exactly. Use only digits and commas. No spaces or explanation.\n' + answer)
        ids = prefix + tok.encode(records)[:size - len(prefix) - len(copy) - len(tail)] + copy + tail
        expected = tok.encode(answer) + [2]
        assert len(ids) == size and tok.decode(expected[:-1]) == answer and len(expected) < 1536
        return {'ids': ids, 'expected': expected}

    streams = [task(i, 1281, 432) for i in range(2)]
    return {'backlog': (96, streams + [task(i, 3073, 32) for i in range(2, 6)]),
            'new_stream': (8, streams + [task(2, 4097, 32)]), 'decode': (0, streams)}


def run(child, groups, trace):
    def send(cmd):
        child.stdin.write(cmd.encode())
        child.stdin.flush()

    def receive():
        while True:
            raw = child.stdout.readline()
            stamp = time.monotonic_ns()
            if not raw:
                raise EOFError('engine exited')
            trace.write(f'{stamp} {raw.decode()}')
            f = raw.decode().split()
            if f and f[0] not in ('CONV', 'PP', 'PL', 'PT', 'REUSED', 'PROGRESS', 'VIDEO'):
                return stamp, f

    result = {}
    info = {}
    while True:
        _, f = receive()
        if f[0] == 'INFO':
            info.update(v.split('=', 1) for v in f[1:] if '=' in v)
        else:
            assert f == ['READY', '65536', 'stop'], f
            break
    assert info['batch_slots'] == '6' and info['batch_prefill'] == '1' and info['slot_cache'] == '0'
    for name, (trigger, tasks) in groups.items():
        commands = []
        for i, job in enumerate(tasks):
            send('PROMPTI ' + ','.join(map(str, job['ids'])) + '\n')
            _, f = receive()
            assert f[0] == 'PROMPT' and len(f) == 3 and int(f[2]) == len(job['ids']), f
            commands.append(f'BGEN {i} 1536 #{int(f[1])}\n')
        rows = [{'prompt': len(t['ids']), 'tokens': [], 'bursts': [], 'progress': []} for t in tasks]
        origin = time.monotonic_ns()
        trace.write(f'{origin} START {name}\n')
        send(''.join(commands[:2]))
        joined = None
        admitted = set()
        done = set()
        while len(done) < len(rows):
            now, f = receive()
            elapsed = (now - origin) / 1e6
            tag = f[0]
            if tag == 'RESUME':
                assert f[1] == '0'
                continue
            if tag not in ('BADM', 'BR', 'BT', 'BDONE'):
                raise RuntimeError(f)
            i = int(f[1])
            assert 0 <= i < len(rows) and i not in done
            row = rows[i]
            if tag == 'BADM':
                assert i not in admitted and f[2:] == ['2', str(row['prompt']), '0'], f
                admitted.add(i)
                continue
            assert i in admitted
            if tag == 'BR':
                pos = int(f[2])
                assert 0 < pos < row['prompt'] and (not row['progress'] or pos > row['progress'][-1][1])
                row['progress'].append([elapsed, pos])
            elif tag == 'BT':
                assert row['progress'][-1][1] == row['prompt'] - 1 and len(f) > 2
                row['tokens'].extend(map(int, f[2:]))
                row['bursts'].append([elapsed, len(f) - 2])
                if trigger and joined is None and min(len(r['tokens']) for r in rows[:2]) >= trigger:
                    stamp = time.monotonic_ns()
                    joined = (stamp - origin) / 1e6
                    trace.write(f'{stamp} JOIN {name}\n')
                    send(''.join(commands[2:]))
            else:
                assert len(f) == 7 and int(f[2]) == len(row['tokens']), f
                row.update(finish=f[3], end_ms=elapsed, decode_ms=float(f[4]), accepted=int(f[5]), drafted=int(f[6]),
                           exact=row['tokens'] == tasks[i]['expected'])
                done.add(i)
        assert not trigger or joined is not None
        send(''.join('PFREE ' + command.split('#')[1] for command in commands))
        trace.flush()
        result[name] = {'joined_ms': joined, 'slots': rows}
    send('QUIT\n')
    return result


def metrics(case):
    rows = case['slots']
    start = case['joined_ms']
    last = max(r['end_ms'] for r in rows)
    totals = {'output': sum(len(r['tokens']) for r in rows), 'wall_ms': last,
              'hashes': [hashlib.sha256(json.dumps(r['tokens']).encode()).hexdigest() for r in rows],
              'exact': [r['exact'] for r in rows], 'stops': [r['finish'] for r in rows]}
    if start is None:
        return totals
    first = [r['bursts'][0][0] for r in rows[2:]]
    end = max(first)
    gaps = []
    counts = []
    for r in rows[:2]:
        events = r['bursts']
        gaps.extend(t - prev for (prev, _), (t, _) in zip(events, events[1:]) if t > start and prev < end)
        counts.append(sum(n for t, n in events if start < t <= end))
    totals.update(ttft_ms=[t - start for t in first], mixed_ms=end - start, mixed_tokens=counts,
                  input=sum(r['prompt'] - 1 for r in rows[2:]), max_gap_ms=max(gaps),
                  progress=[len(r['progress']) for r in rows[2:]], overlap=min(r['end_ms'] for r in rows[:2]) > end)
    return totals
