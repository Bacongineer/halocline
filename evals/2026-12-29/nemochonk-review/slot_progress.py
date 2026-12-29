"""Run the existing six-slot NemoChonk cases and check simultaneous progress."""
import json
from pathlib import Path
import runpy
import subprocess
import sys


work = runpy.run_path('evals/2026-12-27/mistral5-mixed/workload.py')
arguments = work['arguments']


def verify(case):
    metrics = work['metrics'](case)
    slots = case['slots']
    assert all(metrics['exact']) and set(metrics['stops']) == {'stop'}, metrics
    if case['joined_ms'] is not None:
        assert metrics['overlap'], metrics
    first = max(s['bursts'][0][0] for s in slots)
    last = min(s['end_ms'] for s in slots)
    advance = [sum(n for t, n in s['bursts'] if first < t < last) for s in slots]
    assert min(advance) > 0, (first, last, advance)
    return dict(metrics, first_all_ms=first, first_done_ms=last, concurrent_tokens=advance)


def main():
    engine, pack, profile, folder = sys.argv[1:]
    out = Path(folder)
    out.mkdir()
    groups = work['fixtures'](pack)
    with (out / 'trace').open('x') as trace, (out / 'engine.log').open('x') as log:
        with subprocess.Popen([engine, *arguments(pack, profile)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=log) as child:
            try:
                cases = work['run'](child, groups, trace)
                if child.wait(timeout=20):
                    raise RuntimeError('engine failed')
            finally:
                if child.poll() is None:
                    child.kill()
    (out / 'rows.json').write_text(json.dumps(cases) + '\n')
    assert {n: len(c['slots']) for n, c in cases.items()} == {'backlog': 6, 'new_stream': 3, 'decode': 2}
    metrics = {n: verify(c) for n, c in cases.items()}
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print('PASS', {n: m['concurrent_tokens'] for n, m in metrics.items()})


if __name__ == '__main__':
    main()
