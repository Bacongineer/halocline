"""Pass the 6deae107 and candidate object directories and a new output directory. No engine load."""
import hashlib
from pathlib import Path
from statistics import median
import subprocess as sp
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
assert root == Path(sp.check_output(['git', '-C', root, 'rev-parse', '--show-toplevel'], text=True).strip())
build = root / 'build'
assert 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in (build / 'CMakeCache.txt').read_text()
assert 'no work to do' in sp.check_output(['ninja', '-C', build, '-n', 'mistral5_indexer_test'], text=True)
base, candidate, work = map(Path, sys.argv[1:])
work.mkdir()
cuda = Path('/opt/cuda/targets/x86_64-linux')
tc = build / 'CMakeFiles/model_mistral5.dir/src/models/mistral5/kernels/indexer_tc.cu.o'
for arm, directory in zip('AB', [base, candidate]):
    objects = [directory / 'indexer.cu.o', directory / 'fp8_cache.cu.o', tc]
    print(arm, *(hashlib.sha256(obj.read_bytes()).hexdigest() for obj in objects), '-o', work / arm)
    flags = ['-DCANDIDATE'] if arm == 'B' else []
    sp.run(['c++', '-std=c++20', '-O3', '-Wall', '-Wextra', '-Werror', *flags, '-I', root / 'include',
            '-isystem', cuda / 'include', here / 'rank.cpp', *objects, cuda / 'lib/libcudart.so', '-o', work / arm], check=True)
print(sp.check_output(['nvidia-smi', '--query-gpu=name,power.limit', '--format=csv,noheader'], text=True).strip())
samples = {}
order = 'ABBAABBA'
for i, arm in enumerate(order):
    output = work / f'{i}.bin'
    lines = sp.check_output([work / arm, output], text=True).splitlines()
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    if not i:
        expected = digest
        print('Output SHA256', expected, output.stat().st_size, 'bytes')
    assert digest == expected and output.stat().st_size > 0
    for line in lines:
        key, us = line.split()
        assert len(samples.setdefault(key, [])) == i and float(us) > 0
        samples[key].append(float(us))
    assert len(samples) == 32 and all(len(v) == i + 1 for v in samples.values())
print('rows/depth, median us for 7 x 60 selections,', order, '| time change')
for key, row in samples.items():
    a, b = [median(t for t, who in zip(row, order) if who == arm) for arm in 'AB']
    print(key, *row, f'| {b / a - 1:+.1%}')
