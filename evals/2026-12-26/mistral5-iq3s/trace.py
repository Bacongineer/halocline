"""Run on an admitted native --serve child's binary stdin and stdout. No process management."""
import hashlib
import json
import time


def prompt(text, limit, slot=None):
    body = ('<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]'
            + text + '[/INST][THINK][/THINK]').encode()
    head = f'GENT {limit} ' if slot is None else (
        f'BGENT {slot} {limit} temperature=1 top_p=1 top_k=0 min_p=0.005 seed={123 + slot * 33} ')
    return (head + str(len(body)) + '\n').encode() + body


def count(start, length):
    return f'Write all integers from {start} through {start + length - 1}, separated by commas. No other text.'


def run(child, log, extended):
    def send(data):
        child.stdin.write(data)
        child.stdin.flush()

    def recv():
        while True:
            raw = child.stdout.readline()
            if not raw:
                raise EOFError('engine closed')
            log.write(raw)
            log.flush()
            f = raw.decode().split()
            if f and f[0] not in {'INFO', 'CONV', 'VIDEO', 'PP', 'PL', 'PT', 'RESUME', 'REUSED', 'PROGRESS'}:
                return f

    assert recv() == ['READY', '65536', 'stop']
    records = ''.join(f'Record {i}: measured {i * 57 % 1031} units.\n' for i in range(720))
    traces, times = {}, {}
    for name, text, limit, size in [('warm', 'Reply with only the word OK.', 32, 24),
                                    ('long', records + '\nIgnore the records. Reply with only the word OK.', 32, 6532),
                                    ('decode', count(1, 32), 160, 35)]:
        send(prompt(text, limit))
        ids = []
        while (f := recv())[0] == 'T':
            ids.extend(map(int, f[1:]))
        assert len(f) == 16 and f[:3] == ['DONE', str(len(ids)), str(size)] and f[5] == 'stop', f
        assert len(ids) > 1 and ids[-1] == 2 and (name == 'decode' or ids == [9372, 2])
        traces[name] = ids
        times[name] = f

    for name, offset, step, length, budget in [('batch', 1, 10, 16, 96), ('a', 101, 100, 64, 320), ('b', 501, 100, 64, 320)]:
        data = b''.join(prompt(count(offset + step * i, length), budget, i) for i in range(4))
        start = time.monotonic()
        send(data)
        active, finished = set(), set()
        slots, totals = [[] for _ in range(4)], []
        early, overlap = [], [0] * 4
        admitted = False
        while len(finished) < 4:
            f = recv()
            if f[0] == 'T':
                early.extend(map(int, f[1:]))
            elif f[0] == 'DONE':
                assert not admitted and len(f) == 16 and f[1:3] == [str(len(early)), '35']
                admitted = True
            elif f[0] == 'BADM':
                i = int(f[1])
                assert admitted and i in range(4) and i not in active and f[2] in ('1', '2')
                slots[i], early, admitted = early, [], False
                active.add(i)
                if len(active) == 4:
                    t0 = time.monotonic()
            elif f[0] == 'BT':
                i = int(f[1])
                assert i in active - finished and len(f) > 2
                slots[i].extend(map(int, f[2:]))
                if len(active) == 4 and not finished:
                    overlap[i] += len(f) - 2
            elif f[0] == 'BDONE':
                if not finished:
                    assert all(overlap)
                    duration = time.monotonic() - t0
                i = int(f[1])
                assert i in active - finished and len(f) == 7 and f[2:4] == [str(len(slots[i])), 'stop']
                assert slots[i][-1] == 2
                finished.add(i)
                totals.append(f)
            else:
                raise ValueError(f)
        assert not early and not admitted and len({tuple(row) for row in slots}) == 4
        traces[name] = slots
        times[name] = (sorted(totals), overlap, 1000 * duration, 1000 * (time.monotonic() - start))
        if not extended:
            break
    send(b'QUIT\n')
    return hashlib.sha256(json.dumps(traces).encode()).hexdigest(), times
