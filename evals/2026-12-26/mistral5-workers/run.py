"""Run with the directory of the db801467 objects and a new directory for the output."""
from pathlib import Path
from statistics import median
import hashlib
import subprocess as sp
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
assert root == Path(sp.check_output(['git', '-C', root, 'rev-parse', '--show-toplevel'], text=True).strip())
build = root / 'build'
assert 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in (build / 'CMakeCache.txt').read_text()
assert 'no work to do' in sp.check_output(['ninja', '-C', build, '-n', 'mistral5_gdp_window_test'], text=True)
base, work = map(Path, sys.argv[1:])
work.mkdir()
header = 'include/halo/models/mistral5/kernels.hpp'
(work / header).parent.mkdir(parents=True)
(work / header).write_bytes(sp.check_output(['git', '-C', root, 'show', 'db80146700e38b62671cf228a8e2bbe0dea8208a:' + header]))
cuda = Path('/opt/cuda/targets/x86_64-linux')
model = build / 'CMakeFiles/model_mistral5.dir/src/models/mistral5/kernels'
for arm, path in [('A', base), ('B', model)]:
    obj = path / 'ops.cu.o'
    flags = ['-I', work / 'include'] if arm == 'A' else ['-DCANDIDATE']
    print(arm, hashlib.sha256(obj.read_bytes()).hexdigest(), '-o', work / arm)
    sp.run(['c++', '-std=c++20', '-O3', '-Wall', '-Wextra', '-Werror', *flags, '-I', root / 'include',
            '-isystem', cuda / 'include', here / 'gdp.cpp', obj, model / 'gdp_tc.cu.o',
            build / 'libkernels.a', cuda / 'lib/libcudart.so', '-o', work / arm], check=True)
print(sp.check_output(['nvidia-smi', '--query-gpu=name,power.limit', '--format=csv,noheader'], text=True).strip())
samples = {}
order = 'ABBAABBA'
for i, arm in enumerate(order):
    dest = work / f'{i}.bin'
    result = sp.check_output([work / arm, dest], text=True, timeout=40)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if i == 0:
        expected = digest
        print('FP32, Q8_1, live state and snapshots', digest, dest.stat().st_size, 'bytes')
    assert expected == digest and dest.stat().st_size > 0
    for line in result.splitlines():
        key, us = line.split()
        assert len(samples.setdefault(key, [])) == i and float(us) > 0
        samples[key].append(float(us))
    assert set(samples) == set('012348') and all(len(values) == i + 1 for values in samples.values())
print(order, 'T=0: four sessions. Median us/call over 9 x 512 calls.')
for key, row in samples.items():
    a, b = [median(t for t, who in zip(row, order) if who == arm) for arm in 'AB']
    print(key, *row, '|', round(a, 4), round(b, 4), f'{b / a - 1:+.1%}')
