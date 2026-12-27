"""Run one arm on an idle card: python3 steps.py BIN PACK PROFILE OUTPUT."""
import json
from pathlib import Path
import subprocess
import sys

from workload import arguments, fixtures, metrics, run


def main():
    binary, pack, profile, folder = map(Path, sys.argv[1:])
    groups = fixtures(pack)
    folder.mkdir()
    with (folder / 'engine.log').open('xb') as log, (folder / 'trace').open('x') as trace:
        with subprocess.Popen([binary, *arguments(pack, profile)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=log) as engine:
            try:
                result = run(engine, groups, trace)
                if engine.wait(timeout=15):
                    raise RuntimeError('engine failed')
            finally:
                if engine.poll() is None:
                    engine.kill()
    (folder / 'rows.json').write_text(json.dumps(result))
    for name, case in result.items():
        line = metrics(case)
        print(json.dumps(dict(case=name, **line)))
        assert all(f == 'stop' for f in line['stops']) and all(line['exact'])
        if name != 'decode':
            assert line['overlap'] and min(line['mixed_tokens']) > 0


if __name__ == '__main__':
    main()
