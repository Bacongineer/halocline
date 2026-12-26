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


def run(child, log, case):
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
                assert i in range(n) and i not in admitted and len(f) == 3 and f[2] in ('1','2')
                assert pending and int(pending[2]) == sizes[i], (pending, f)
                reused[i] = int(pending[8])
                admitted.add(i)
                ids[i], early, pending = early, [], None
                if len(admitted) == n:
                    t0 = now
            elif f[0] == 'BT':
                i = int(f[1])
                assert i in admitted - finished and len(f) > 2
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
        assert not pending and not early and t0 and t1 > t0 and min(counts) > 0 and len({tuple(x) for x in ids}) == n
        records[name] = dict(ms=(t1-t0)*1000, rate=sum(counts)/(t1-t0), overlap=counts, reused=reused,
                             admission_ms=(t0-start)*1000, max_gap_ms=max(gaps)*1000)
        traces[name] = ids
        log.flush()

    assert recv() == ['READY','65536','stop']
    solo('warm', 0, 'Reply with only the word OK.', 24)
    assert traces['warm'] == [9372, 2]
    solo('solo', 0, short[0], 35)
    batch('short4', short[:4], [35]*4)
    batch('short8', short, [35]*8)
    batch('prose8', prose, prose_lengths)
    if case == 'adaptive':
        prime = deep[7].split('Record 1740:')[0] + deep[7][deep[7].rindex('\nIgnore the records.'):]
        solo('prime', 7, prime, 16490)
        batch('mixed', short[:7]+deep[7:], [35]*7+lengths[7:])
    else:
        for i, prompt in enumerate(deep):
            solo(f'slot{i}', i, prompt, lengths[i])
        batch('deep8', deep, lengths)
        assert records['deep8']['reused'] == [x-1 for x in lengths]
    send(b'QUIT\n')
    return records, traces
