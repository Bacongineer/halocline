"""Probe native prefix matching, admission and two concurrent slots on the same engine."""
import json
from pathlib import Path
import subprocess
import sys


def command(engine, pack, profile):
    return [str(engine), '--serve', '--model', str(pack), '--gpu', '0', '--batch', '2', '--prompt-cache', '3',
            '--trunk', 'bf16', '--vision-weights', 'on-demand', '--resident-experts', '--kv', 'fp8', '--prefill', '2048',
            '--kv-resident', '5120', '--max-context', '65536', '--spec', '3', '--suffix-draft', '0', '--mtp-window', '32768',
            '--expert-profile', str(profile), '--expert-cache', '6000', '--adapt-swaps', '0', '--short-read', '64']


def fixture(pack):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from serve.engine.modelfile import ModelFile, tokenizer_files
    from tokenizer import TekkenTokenizer
    tok = TekkenTokenizer.from_pack(tokenizer_files(ModelFile(str(pack))))
    start = tok.encode('<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]', parse_special=True)
    tail = tok.encode('[/INST][THINK][/THINK]', parse_special=True)
    return tasks(tok, start, tail, [3], [2], 512)


def tasks(tok, start, tail, next_turn, stop, padding):
    def task(prefix, color, number, length):
        answer = ','.join(map(str, range(number, number + 8)))
        instruction = '\nIgnore the padding. Copy this line exactly. Only the digits and commas.\n' + answer
        ids = prefix + tok.encode('ab' + color * length + instruction) + tail
        expected = tok.encode(answer) + stop
        assert len(expected) < 64 and tok.decode(expected[:-len(stop)]) == answer
        return {'ids': ids, 'expected': expected}

    cold = task(start, ' blue', 101, padding)
    edit = task(start, ' blue', 201, padding)
    turn = edit['ids'] + edit['expected'] + next_turn
    follow = task(turn, ' red', 301, 128)
    more = task(follow['ids'] + follow['expected'] + next_turn, ' blue', 401, 128)
    early = task(start, ' green', 501, padding)
    joined = task(start, ' black', 601, padding)
    pos = len(start)
    assert joined['ids'][pos:pos + 1] == tok.encode('ab')
    split = joined['ids'][:pos] + tok.encode('a') + tok.encode('b') + joined['ids'][pos + 1:]
    assert tok.decode(split) == tok.decode(joined['ids']) and len(split) == len(joined['ids']) + 1
    solo = {'cold': cold, 'retry': cold, 'edit': edit, 'repeat': edit, 'append': follow, 'append2': more,
            'rollback': edit, 'early': early, 'split': dict(joined, ids=split), 'replay': joined}
    batch = [task(start, color, n, padding) for color, n in [(' white', 701), (' red', 801)]]
    changed = [task(start, color, n, padding) for color, n in [(' white', 702), (' red', 802)]]
    return {'solo': solo, 'batch': batch, 'changed': changed}


def memory(pid):
    lines = Path(f'/proc/{pid}/status').read_text().splitlines()
    fields = dict(line.split(':', 1) for line in lines if ':' in line)
    return {k: int(fields[k].split()[0]) for k in ('VmRSS', 'VmHWM', 'RssAnon')}


def exercise(p, case, log):
    def send(line):
        p.stdin.write(line + '\n')
        p.stdin.flush()

    def receive(*tags):
        for line in p.stdout:
            log.write(line)
            f = line.split()
            if not f or line.startswith('auto flags: '):
                continue
            if f[0] in tags:
                return f
            if f[0] not in ('INFO', 'PP', 'PL', 'CONV', 'PROGRESS', 'VIDEO'):
                raise RuntimeError((tags, line))
        raise EOFError(tags)

    def match(job, slot):
        ids = job['ids']
        send('PROMPTI ' + ','.join(map(str, ids)))
        _, handle, count = receive('PROMPT')
        assert int(count) == len(ids)
        send('PMATCH ' + handle + ' 64')
        _, echoed, *slots = receive('PMATCH')
        assert handle == echoed and len(slots) == 2
        hit, held = map(int, slots[slot].split(':'))
        return handle, hit, held

    ready = receive('READY')
    assert ready[2] == 'stop'
    result = {'initial_KiB': memory(p.pid), 'solo': {}}
    for name, job in case['solo'].items():
        h, hit, held = match(job, 0)
        send('GEN 64 #' + h)
        _, n, cap, physical, remaining = receive('PT')
        assert int(n) == len(job['ids']) and cap == remaining == '64'
        resumed = int(receive('RESUME')[1])
        assert resumed == int(receive('REUSED')[1])
        reply = []
        while (f := receive('T', 'DONE'))[0] == 'T':
            reply.append(int(f[1]))
        assert len(f) == 16 and int(f[1]) == len(reply) and int(f[2]) == int(physical)
        assert int(f[8]) == resumed and int(f[14]) == int(physical) - resumed
        result['solo'][name] = dict(canonical=int(n), physical=int(physical), held=held, match=hit, reused=resumed,
                                    output=reply, finish=f[5], exact=reply == job['expected'], prefill_ms=float(f[3]),
                                    decode_ms=float(f[4]), memory_KiB=memory(p.pid))
        send('PFREE ' + h)

    handles = [match(job, i)[0] for i, job in enumerate(case['batch'])]
    send('\n'.join(f'BGEN {i} 64 #{h}' for i, h in enumerate(handles)))
    rows = [dict(tokens=[], reads=[]) for _ in handles]
    admitted = 0
    done = set()
    events = []
    while len(done) < len(rows):
        f = receive('PT', 'RESUME', 'REUSED', 'T', 'DONE', 'BADM', 'BR', 'BT', 'BDONE')
        tag = f[0]
        if tag == 'PT':
            assert int(f[1]) == len(case['batch'][admitted]['ids']) == int(f[3])
        elif tag == 'RESUME':
            rows[admitted]['reused'] = int(f[1])
        elif tag == 'REUSED':
            assert int(f[1]) == rows[admitted]['reused']
        elif tag == 'DONE':
            assert int(f[1]) == len(rows[admitted]['tokens']) and int(f[8]) == rows[admitted]['reused']
        elif tag == 'T':
            rows[admitted]['tokens'].append(int(f[1]))
        elif tag == 'BADM':
            assert int(f[1]) == admitted and f[2] in ('1', '2')
            if len(f) > 3:
                assert int(f[3]) == len(case['batch'][admitted]['ids']) and int(f[4]) == rows[admitted]['reused']
            admitted += 1
        elif tag in ('BR', 'BT', 'BDONE'):
            i = int(f[1])
            assert 0 <= i < admitted and i not in done
            if tag == 'BR':
                rows[i]['reads'].append(int(f[2]))
            elif tag == 'BT':
                rows[i]['tokens'].extend(map(int, f[2:]))
                events.append(i)
            else:
                assert len(f) == 7 and int(f[2]) == len(rows[i]['tokens'])
                rows[i].update(finish=f[3], exact=rows[i]['tokens'] == case['batch'][i]['expected'])
                done.add(i)
                if len(done) == 1:
                    result['overlap'] = set(events) == {0, 1} and set(events[max(events.index(j) for j in (0, 1)) + 1:]) == {0, 1}
    for i, h in enumerate(handles):
        send('PFREE ' + h)
        for group in ('batch', 'changed'):
            h2, hit, held = match(case[group][i], i)
            rows[i][group + '_match'] = hit
            rows[i]['held'] = held
            send('PFREE ' + h2)
    result.update(batch=rows, final_KiB=memory(p.pid))
    send('QUIT')
    return result


if __name__ == '__main__':
    engine, pack, profile = sys.argv[1:]
    sample = fixture(pack)
    with subprocess.Popen(command(engine, pack, profile), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            print(json.dumps(exercise(proc, sample, sys.stderr)))
            assert proc.wait(timeout=15) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
