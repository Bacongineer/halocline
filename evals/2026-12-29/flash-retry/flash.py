"""Run the replayed-prefix fixture against a pinned Flash-Next placement."""
import json
from pathlib import Path
import runpy
import subprocess
import sys


def arguments(pack, profile):
    return ['--resident-experts', '--expert-cache', '6000', '--expert-profile', str(profile), '--adapt-swaps', '0',
            '--prefill', '4096', '--suffix-draft', '0', '--pool-affinity', 'all', '--pool-workers', '12']


if __name__ == '__main__':
    root, engine, pack, profile, folder = sys.argv[1:]
    assert __debug__
    replay = runpy.run_path(str(Path(root) / 'evals/2026-12-28/replayed-prefix/qwen.py'))
    case = replay['fixture'](pack)
    command = replay['command'](engine, pack) + arguments(pack, profile)
    out = Path(folder)
    out.mkdir()
    with (out / 'engine.log').open('x') as log, (out / 'protocol.txt').open('x') as trace:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as p:
            try:
                rows = replay['exercise'](p, case, trace)
                assert p.wait(20) == 0
            finally:
                if p.poll() is None:
                    p.kill()
    assert 'INFO text_prompt=1' in (out / 'protocol.txt').read_text().splitlines()
    assert rows[1]['reused'] == case['turn'] > 0
    assert len({r['ids_sha256'] for r in rows}) == 1
    (out / 'result.json').write_text(json.dumps(rows, indent=2) + '\n')
    print('Flash-Next checkpoint reused', case['turn'], 'fresh', rows[1]['physical'] - case['turn'])
