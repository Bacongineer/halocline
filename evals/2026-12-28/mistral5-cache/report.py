"""Compare the completed native traces, not the order of individual token bursts."""
import json
from pathlib import Path
import sys

runs = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
assert len(runs) == 4
names = ('cold', 'retry', 'edit', 'repeat', 'append', 'append2', 'rollback', 'early', 'split', 'replay')
print('arm case canonical physical held match reused prefill_ms decode_ms output finish RSS_KiB')
for arm, r in zip(('A1', 'B1', 'B2', 'A2'), runs):
    changed = arm.startswith('B')
    assert tuple(r['solo']) == names and len(r['batch']) == 2 and r['overlap']
    for name, row in r['solo'].items():
        assert row['match'] == row['reused'] and row['finish'] == 'stop' and row['exact']
        assert row['output'] == runs[0]['solo'][name]['output']
        print(arm, name, row['canonical'], row['physical'], row['held'], row['match'], row['reused'],
              row['prefill_ms'], row['decode_ms'], len(row['output']), row['finish'], row['memory_KiB']['VmRSS'])
    cases = r['solo']
    boundary = cases['cold']['canonical'] - 1
    assert cases['retry']['reused'] == cases['repeat']['reused'] == boundary
    assert cases['edit']['reused'] == (boundary - 64 if changed else 0)
    assert cases['early']['reused'] == 0
    assert cases['replay']['reused'] == (cases['split']['canonical'] - 1 if changed else 0)
    for i, slot in enumerate(r['batch']):
        assert slot['tokens'] == runs[0]['batch'][i]['tokens'] and slot['finish'] == 'stop' and slot['exact']
        assert slot['batch_match'] == boundary and slot['changed_match'] == cases['edit']['reused']
        print(arm, 'slot', i, 'reads', *slot['reads'], 'retry', slot['batch_match'], 'edit', slot['changed_match'],
              'output', len(slot['tokens']), slot['finish'])
    print(arm, 'initial RSS KiB', r['initial_KiB']['VmRSS'], 'final high water KiB', r['final_KiB']['VmHWM'])
print('All replies match the expected token IDs. Both slots made progress before the first completion in each run.')
