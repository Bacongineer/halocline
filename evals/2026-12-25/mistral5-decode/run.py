"""Compare sm_89 Release objects. Supply the directory with ops.cu.o, indexer.cu.o and iq_kernels.cu.o from the control build (7b1b08f7).
Supply a new directory path for executables and output bytes as the second argument.
Run with python3 -B after ninja -C build mistral5_shared_kv_test iq_multi_parity. No engine load.
"""
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess as sp
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
base = '7b1b08f74605b6d6ddfc86a1e025118f5a9ec422'
control, work = map(Path, sys.argv[1:])
assert root == Path(sp.check_output(['git', '-C', root, 'rev-parse', '--show-toplevel'], text=True).strip())
build = root / 'build'
assert 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in (build / 'CMakeCache.txt').read_text()
assert 'no work to do' in sp.check_output(['ninja', '-C', build, '-n', 'mistral5_shared_kv_test', 'iq_multi_parity'], text=True)
sys.path.insert(0, str(root / 'tools'))
from model_file import ModelFile

pack = ModelFile(str(root / 'models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.halo'))
layer = json.loads(pack.read('experts.layout'))['layers'][0]
assert [layer[k]['type_id'] for k in ('w1', 'w2')] == [21, 18]
assert [layer[k]['bytes'] for k in ('w1', 'w2')] == [1351680, 1204224]
assert layer['expert_offset_stride'] == layer['blob_bytes'] == 2555904
offset = pack.section('experts')[0] + layer['offset']
print(Path(pack.path).name, 'offset', offset, 'control', base)
work.mkdir()
header = 'include/halo/models/mistral5/kernels.hpp'
(work / header).parent.mkdir(parents=True)
(work / header).write_bytes(sp.check_output(['git', '-C', root, 'show', f'{base}:{header}']))
source = (here / 'kernels.cpp').read_text()
assert source.count(', 0, scratch);') == 1
cuda = Path('/opt/cuda/targets/x86_64-linux')
model = build / 'CMakeFiles/model_mistral5.dir/src/models/mistral5/kernels'
objects = [model / 'ops.cu.o', model / 'indexer.cu.o', build / 'CMakeFiles/kernels.dir/src/kernels/cuda/iq_kernels.cu.o']
for arm in 'AB':
    files = [control / p.name for p in objects] if arm == 'A' else objects
    print(arm, *(hashlib.sha256(p.read_bytes()).hexdigest() for p in files))
    includes = ['-I', work / 'include'] if arm == 'A' else []
    body = source.replace(', 0, scratch);', ', 0);') if arm == 'A' else source
    sp.run(['c++', '-std=c++20', '-O3', '-Wall', '-Wextra', '-Werror', *includes, '-I', root / 'include',
            '-isystem', cuda / 'include', '-x', 'c++', '-', '-x', 'none', *files, model / 'gdp_tc.cu.o',
            cuda / 'lib/libcudart.so', '-o', work / arm], text=True, input=body, check=True)

print(sp.check_output(['nvidia-smi', '--query-gpu=name,power.limit', '--format=csv,noheader'], text=True).strip())
order = 'ABBAABBA'
samples = {}
for i, arm in enumerate(order):
    output = work / f'{i}.bin'
    result = sp.check_output([work / arm, pack.path, str(offset), output], text=True)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    if not i:
        expected = digest
        print('Output SHA256', digest, output.stat().st_size, 'bytes')
    assert digest == expected and output.stat().st_size > 0
    for line in result.splitlines():
        key, us = line.split()
        assert float(us) > 0 and len(samples.setdefault(key, [])) == i
        samples[key].append(float(us))
    assert len(samples) == 42 and all(len(row) == i + 1 for row in samples.values())
print('us/call, median of 7 x 40 calls per launch,', order, '| time change')
for label, row in samples.items():
    a, b = [median(t for t, who in zip(row, order) if who == arm) for arm in 'AB']
    print(label, *row, f'| {b / a - 1:+.1%}')
