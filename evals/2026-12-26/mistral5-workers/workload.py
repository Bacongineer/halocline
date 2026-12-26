"""Native IQ3_S workload for an admitted --serve process with four slots."""
import time


def instruction(start, count):
    return f'Write all integers from {start} through {start + count - 1}, separated by commas. No other text.'


def long_request(slot):
    records = ''.join(f'Record {j}: measured {(j * 57 + slot * 19) % 1031} units.\n' for j in range(1730 + slot * 9))
    return records + '\nIgnore the records. ' + instruction(101 + 100 * slot, 64)


lengths = [16393, 16480, 16570, 16665]
long = [long_request(i) for i in range(4)]
solo = [('warm', 0, 'Reply with only the word OK.', 24, 32), ('short', 0, instruction(1, 32), 35, 160)]
solo += [(f'slot{i}', i, text, lengths[i], 320) for i, text in enumerate(long)]


def encode(content, slot, limit, batch):
    body = ('<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]' + content +
            '[/INST][THINK][/THINK]').encode()
    cmd = f'SGENT {slot} {limit}'
    if batch:
        cmd = f'BGENT {slot} {limit} temperature=1 top_p=1 top_k=0 min_p=0.005 seed={123 + slot * 33}'
    return f'{cmd} {len(body)}\n'.encode() + body


def run(child, log):
    def send(data):
        child.stdin.write(data)
        child.stdin.flush()

    def recv():
        while True:
            raw = child.stdout.readline()
            if not raw:
                raise RuntimeError('engine closed')
            log.write(raw)
            fields = raw.decode().split()
            if not fields:
                continue
            tag = fields[0]
            if tag.startswith(('ERR', 'BERR')):
                raise RuntimeError(raw.decode())
            if tag not in {'INFO', 'CONV', 'VIDEO', 'PP', 'PL', 'PT', 'RESUME', 'REUSED', 'PROGRESS'}:
                return fields

    def done(f, ids):
        assert f[0] == 'DONE' and len(f) == 16 and int(f[1]) == len(ids), (f, len(ids))
        return dict(n=int(f[1]), prompt=int(f[2]), prompt_ms=float(f[3]), decode_ms=float(f[4]), finish=f[5],
                    draft=list(map(int, f[6:8])), reused=int(f[8]), hits=int(f[9]), lookups=int(f[10]), read=int(f[14]))

    assert recv() == ['READY', '65536', 'stop']
    results, traces = {}, {}
    for key, slot, text, expected, limit in solo:
        send(encode(text, slot, limit, False))
        ids = []
        while (f := recv())[0] == 'T':
            ids.extend(map(int, f[1:]))
        row = done(f, ids)
        assert row['prompt'] == expected and row['finish'] == 'stop' and len(ids) > 1 and ids[-1] == 2, row
        if key == 'warm':
            assert ids == [9372, 2]
        results[key], traces[key] = row, ids
        log.flush()

    for name, texts in [('deep', long), ('batch', [instruction(501 + 100 * i, 64) for i in range(4)])]:
        data = b''.join(encode(text, i, 320, True) for i, text in enumerate(texts))
        start = time.monotonic()
        send(data)
        tokens, counts, reused = [[] for _ in range(4)], [0] * 4, [0] * 4
        admitted, finished = set(), set()
        early, admit, stats = [], None, []
        while len(finished) < 4:
            f = recv()
            tag = f[0]
            if tag == 'T':
                early.extend(map(int, f[1:]))
            elif tag == 'DONE':
                assert admit is None
                admit = done(f, early)
            elif tag == 'BADM':
                i = int(f[1])
                assert i in range(4) and i not in admitted and admit and f[2] in ('1', '2')
                assert admit['prompt'] == (lengths[i] if name == 'deep' else 35), admit
                reused[i] = admit['reused']
                tokens[i], early, admit = early, [], None
                admitted.add(i)
                if len(admitted) == 4:
                    t0 = time.monotonic()
            elif tag == 'BT':
                i = int(f[1])
                assert i in admitted - finished and len(f) > 2
                tokens[i].extend(map(int, f[2:]))
                if len(admitted) == 4 and not finished:
                    counts[i] += len(f) - 2
            elif tag == 'BDONE':
                if not finished:
                    assert all(counts), counts
                    four_ms = 1000 * (time.monotonic() - t0)
                i = int(f[1])
                assert i in admitted - finished and len(f) == 7 and f[2:4] == [str(len(tokens[i])), 'stop'], f
                assert tokens[i][-1] == 2
                finished.add(i)
                stats.append([i, len(tokens[i]), float(f[4]), int(f[5]), int(f[6])])
            else:
                raise RuntimeError(f)
        assert not early and admit is None and len({tuple(t) for t in tokens}) == 4
        results[name] = dict(slots=sorted(stats), overlap=counts, reused=reused, four_ms=four_ms,
                             wall_ms=1000 * (time.monotonic() - start))
        traces[name] = tokens
        log.flush()
    send(b'QUIT\n')
    return results, traces
