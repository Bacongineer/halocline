"""Run one cold eight-slot arm. Use the same profile for every launch."""
import json
from pathlib import Path
import runpy
import subprocess
import sys


def command(engine, pack, profile):
    return [str(engine), '--serve', '--model', str(pack), '--trunk', 'bf16', '--vision-weights', 'on-demand',
            '--resident-experts', '--ram-reserve-mib', '0', '--prompt-cache', '3', '--kv', 'fp8', '--prefill', '2048',
            '--kv-resident', '5120', '--max-context', '65536', '--spec', '3', '--draft-window', '3',
            '--suffix-draft', '0', '--mtp-window', '32768', '--expert-profile', str(profile), '--expert-cache', '5400',
            '--adapt-swaps', '0', '--batch', '8', '--vision', '--gpu', '0', '--grammar', 'on']


def check(tok, ids):
    def text(seq):
        assert seq[-1] == 2 and 2 not in seq[:-1]
        return tok.decode(seq[:-1])

    def sequence(seq, start):
        return list(map(int, text(seq).strip().split(','))) == list(range(start, start + 64))

    assert text(ids['warm']) == 'OK'
    assert len(ids['prose8']) == 8 and all(len(text(seq).strip()) > 30 for seq in ids['prose8'])
    assert sequence(ids['solo'], 101) and sequence(ids['prime'], 801)
    for key, n in [('short4', 4), ('short8', 8), ('mixed', 8)]:
        assert len(ids[key]) == n
        for i, seq in enumerate(ids[key]):
            assert sequence(seq, 101 + i * 100), (key, i, text(seq))


def main(engine, pack, profile, trace):
    run = runpy.run_path('evals/2026-12-26/mistral5-eight/workload.py')['run']
    tok = runpy.run_path('evals/2026-12-29/nemochonk-review/answers.py')['load_tokenizer'](pack)
    with Path(trace).open('xb') as log, subprocess.Popen(command(engine, pack, profile), stdin=subprocess.PIPE,
                                                        stdout=subprocess.PIPE) as child:
        try:
            rows, ids = run(child, log, 'adaptive')
            assert child.wait(timeout=16) == 0
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    print(json.dumps(dict(rows=rows, ids=ids), sort_keys=True))
    check(tok, ids)


if __name__ == '__main__':
    assert __debug__
    main(*sys.argv[1:])
