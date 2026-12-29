"""Compare the greedy answers with the key and with the earlier BF16 KV build."""
import json
import lzma
from pathlib import Path
import sys

from answers import KEY, STOP


def load(root, mode):
    with lzma.open(root / f'answers-{mode}' / 'results.json.xz', 'rt') as stream:
        data = json.load(stream)
    assert data['mode'] == mode and data['count'] == len(KEY) == 24
    rows = data['results']
    for row, (name, category, _, answer) in zip(rows, KEY, strict=True):
        assert (row['id'], row['category'], row['answer']) == (name, category, answer)
        assert len(row['output_ids']) == row['length'] > 0
        assert row['finish'] in ('stop', 'length')
        stopped = row['finish'] == 'stop' and row['output_ids'][-1] == STOP
        assert row['exact'] == (stopped and row['expected_ids'] == row['output_ids'])
        assert row['score'] == int(stopped and row['output'].strip().casefold() == answer.casefold())
    assert [row['id'] for row in rows if not row['score']] == data['misses']
    return rows


def compare(root):
    if not __debug__:
        raise RuntimeError('Run Python without optimization to enable the checks.')
    reference = load(root, 'ref')
    for mode in ('ref', 'solo', 'batch'):
        rows = reference if mode == 'ref' else load(root, mode)
        assert all(x['expected_ids'] == y['expected_ids'] for x, y in zip(reference, rows, strict=True))
        changed = [r['id'] for old, r in zip(reference, rows, strict=True)
                   if (r['finish'], r['output_ids']) != (old['finish'], old['output_ids'])]
        print(mode, 'key', sum(r['score'] for r in rows), 'strict', sum(r['exact'] for r in rows),
              'stops', sum(r['finish'] == 'stop' for r in rows), 'identical to ref', len(rows) - len(changed))
        print('different from ref:', ', '.join(changed) or 'none')
        for r in rows:
            if not r['score']:
                print(r['id'], 'expected', repr(r['answer']), 'got', repr(r['output']), r['finish'])


if __name__ == '__main__':
    compare(Path(sys.argv[1]))
