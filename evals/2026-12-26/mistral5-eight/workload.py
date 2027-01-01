"""Feed a native eight-slot engine. Record only tokens emitted while all members of a batch are active."""
from pathlib import Path
import runpy
import time

prior = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'mistral5-workers/workload.py'))
encode = prior['encode']
short = [prior['instruction'](101 + 100*i, 64) for i in range(8)]
deep = [prior['long_request'](i) for i in range(8)]
lengths = [16393, 16480, 16570, 16665, 16751, 16840, 16935, 17023]
topics = ['file cache reuse', 'message passing', 'thread pool sizing', 'query planning', 'HTTP keep-alive',
          'memory bandwidth', 'lock contention', 'queueing delays']
prose = ['Explain ' + topic + ' to a software engineer. Write about 150 words and give a concrete example.'
         for topic in topics]
prose_lengths = [37, 36, 37, 36, 37, 36, 36, 37]


def run(child, log, case, context=65536):
    def send(raw):
        child.stdin.write(raw)
        child.stdin.flush()

    def recv():
        while True:
            raw = child.stdout.readline()
            if not raw:
                raise RuntimeError('engine closed')
            log.write(raw)
            f = raw.decode().split()
            if not f:
                continue
            if f[0].startswith(('ERR', 'BERR')):
                raise RuntimeError(raw.decode())
            if f[0] not in {'INFO','CONV','VIDEO','PP','PL','PT','RESUME','REUSED','PROGRESS'}:
                return f

    records, traces = {}, {}

    def solo(name, slot, text, expected):
        send(encode(text, slot, 320, False))
        ids = []
        while (f := recv())[0] == 'T':
            ids.extend(map(int, f[1:]))
        assert len(f) == 16 and f[:3] == ['DONE', str(len(ids)), str(expected)] and f[5] == 'stop', f
        assert len(ids) > 1 and ids[-1] == 2
        records[name] = dict(prompt=expected, prompt_ms=float(f[3]), ms=float(f[4]), count=len(ids),
                             rate=len(ids)*1000/float(f[4]), hits=int(f[9]), lookups=int(f[10]),
                             draft=list(map(int, f[6:8])), reused=int(f[8]))
        traces[name] = ids
        log.flush()

    def batch(name, prompts, sizes):
        n = len(prompts)
        assert n == len(sizes)
        data = b''.join(encode(t, i, 2048 if t in prose else 320, True) for i, t in enumerate(prompts))
        start = time.monotonic()
        send(data)
        admitted, finished = set(), set()
        counts, reused = [0]*n, [0]*n
        ids = [[] for _ in range(n)]
        early, pending, t0, t1 = [], None, None, None
        reading = {}
        gaps, last = [], [None]*n
        while len(finished) < n:
            f = recv()
            now = time.monotonic()
            if f[0] == 'T':
                early.extend(map(int, f[1:]))
            elif f[0] == 'DONE':
                assert not pending and len(f) == 16 and int(f[1]) == len(early), f
                pending = f
            elif f[0] == 'BADM':
                i = int(f[1])
                assert i in range(n) and i not in admitted
                if pending is None:
                    assert not early and len(f) == 5 and f[2] == '2' and int(f[3]) == sizes[i], f
                    reused[i] = int(f[4])
                    assert 0 <= reused[i] < sizes[i]
                    reading[i] = -1
                else:
                    assert len(f) == 3 and f[2] in ('1', '2') and int(pending[2]) == sizes[i], (pending, f)
                    reused[i] = int(pending[8])
                admitted.add(i)
                ids[i], early, pending = early, [], None
                if len(admitted) == n and not reading:
                    t0 = now
            elif f[0] == 'BR':
                i, pos = map(int, f[1:3])
                assert len(f) == 4 and i in reading and reading[i] < pos < sizes[i] and float(f[3]) >= 0, f
                reading[i] = pos
                if pos == sizes[i] - 1:
                    del reading[i]
                if len(admitted) == n and not reading:
                    t0 = now
            elif f[0] == 'BT':
                i = int(f[1])
                assert i in admitted - finished and i not in reading and len(f) > 2
                ids[i].extend(map(int, f[2:]))
                if last[i]:
                    gaps.append(now-last[i])
                last[i] = now
                if t0 and not finished:
                    counts[i] += len(f) - 2
            elif f[0] == 'BDONE':
                if not finished:
                    t1 = now
                i = int(f[1])
                assert i in admitted - finished and len(f) == 7 and f[2:4] == [str(len(ids[i])), 'stop'], f
                assert ids[i][-1] == 2
                finished.add(i)
            else:
                raise RuntimeError(f)
        assert not reading and not pending and not early and t0 and t1 > t0 and min(counts) > 0 and len({tuple(x) for x in ids}) == n
        records[name] = dict(ms=(t1-t0)*1000, rate=sum(counts)/(t1-t0), overlap=counts, reused=reused,
                             admission_ms=(t0-start)*1000, max_gap_ms=max(gaps)*1000)
        traces[name] = ids
        log.flush()

    assert recv() == ['READY', str(context), 'stop']
    solo('warm', 0, 'Reply with only the word OK.', 24)
    assert traces['warm'] == [9372, 2]
    solo('solo', 0, short[0], 35)
    batch('short4', short[:4], [35]*4)
    batch('short8', short, [35]*8)
    batch('prose8', prose, prose_lengths)
    if case in ('adaptive', 'serving'):
        prime = deep[7].split('Record 1740:')[0] + deep[7][deep[7].rindex('\nIgnore the records.'):]
        solo('prime', 7, prime, 16490)
        batch('mixed', short[:7]+deep[7:], [35]*7+lengths[7:])
    else:
        for i, prompt in enumerate(deep):
            solo(f'slot{i}', i, prompt, lengths[i])
        batch('deep8', deep, lengths)
        assert records['deep8']['reused'] == [x-1 for x in lengths]
    if case == 'serving':
        records_text = ''.join(f'Record {i}: measured {i * 57 % 1031} units.\n' for i in range(3600))
        prompt = records_text.replace('Record 743:', 'The code for the elderberry shipment is QZ-7184.\nRecord 743:')
        send(encode(prompt + 'Return only the code for the elderberry shipment.', 1, 64, False))
        ids = []
        while (f := recv())[0] == 'T':
            ids.extend(map(int, f[1:]))
        assert len(f) == 16 and f[:2] == ['DONE', str(len(ids))] and f[5] == 'stop', f
        assert 32000 < int(f[2]) < context and len(ids) > 1 and ids[-1] == 2
        records['recall'] = dict(prompt=int(f[2]), prompt_ms=float(f[3]), reused=int(f[8]))
        traces['recall'] = ids
    send(b'QUIT\n')
    return records, traces
