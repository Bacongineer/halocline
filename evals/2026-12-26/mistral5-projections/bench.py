"""Run with the directory of the three control objects and a new output directory."""
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess as sp
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
assert root == Path(sp.check_output(['git', '-C', root, 'rev-parse', '--show-toplevel'], text=True).strip())
build = root / 'build'
assert 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in (build / 'CMakeCache.txt').read_text()
assert 'no work to do' in sp.check_output(['ninja', '-C', build, '-n', 'iq_multi_parity', 'mistral5_router_test'], text=True)
sys.path.insert(0, str(root / 'tools'))
from model_file import ModelFile

base, dest = map(Path, sys.argv[1:])
dest.mkdir()
pack = ModelFile(str(next((root / 'models').glob('*IQ3_S.halo'))))
tensors = json.loads(pack.read('meta'))['tensors']
start = pack.section('gguf')[0]
inputs = []


def add(label, keys):
    width, = {tensors[key]['shape'][0] for key in keys}
    args = [label, width, len(keys)]
    for key in keys:
        t = tensors[key]
        args.extend([t['type_id'], t['shape'][1], start + t['offset'], t['bytes']])
    inputs.append(' '.join(map(str, args)))


for i in [4, 2, 36, 27, 0, 70]:
    add(f'gdp{i}', [f'layers.{i}.attention.{m}.weight' for m in ('wq', 'wk', 'wv', 'wo_gate')])
add('query', ['layers.5.attention.wq.weight'])
add('route', ['layers.5.routed_expert_down_proj.weight'])
add('draft', [f'mtp_layers.0.attention.{m}.weight' for m in ('wq', 'wk', 'wv', 'indexer.wk')])
print(Path(pack.path).name, 'input width, matrix count, then type, rows, absolute offset, bytes')
print(*inputs, sep='\n')
print(sp.check_output(['nvidia-smi', '--query-gpu=name,power.limit', '--format=csv,noheader'], text=True).strip())
cuda = Path('/opt/cuda/targets/x86_64-linux')
model = build / 'CMakeFiles/model_mistral5.dir/src/models/mistral5/kernels'
kernels = build / 'CMakeFiles/kernels.dir/src/kernels/cuda'
order = 'ABBAABBA'
print(order, 'median us per call. Projections: rotating buffers >=96 MiB. Router and BF16: warm buffers.')
for label, paths in [('proj', [kernels / 'iq_kernels.cu.o']), ('route', [model / 'router.cu.o', model / 'proj_rows.cu.o'])]:
    for arm in 'AB':
        objs = [base / p.name for p in paths] if arm == 'A' else paths
        exe = dest / (label + arm)
        print(arm, *(hashlib.sha256(p.read_bytes()).hexdigest() for p in objs), '-o', exe)
        sp.run(['c++', '-std=c++20', '-O3', '-Wall', '-Wextra', '-Werror', '-I', root / 'include', '-isystem',
                cuda / 'include', here / (label + '.cpp'), *objs, build / 'libkernels.a', cuda / 'lib/libcudart.so',
                '-o', exe], check=True)
    times, sizes = {}, {}
    for i, arm in enumerate(order):
        data = dest / f'{label}{i}.bin'
        cmd = [dest / (label + arm)]
        if label == 'proj':
            cmd.append(pack.path)
        result = sp.check_output([*cmd, data], input='\n'.join(inputs) + '\n', text=True, timeout=40)
        digest = hashlib.sha256(data.read_bytes()).hexdigest()
        if i == 0:
            print('output', digest, data.stat().st_size, 'bytes')
            ref = digest
        assert digest == ref and data.stat().st_size > 0
        for line in result.splitlines():
            key, *size, us = line.split()
            assert len(times.setdefault(key, [])) == i and float(us) > 0
            assert sizes.setdefault(key, size) == size
            times[key].append(float(us))
        assert len(times) == (4 * len(inputs) if label == 'proj' else 22)
        assert all(len(row) == i + 1 for row in times.values())
    print('case/rows, samples | A B change | weight GB/s if applicable')
    for key, row in times.items():
        a, b = [median(t for t, who in zip(row, order) if who == arm) for arm in 'AB']
        bandwidth = [round(int(sizes[key][0]) / (1000 * t), 1) for t in (a, b)] if sizes[key] else []
        print(key, *row, '|', round(a, 4), round(b, 4), f'{b/a-1:+.1%}', *bandwidth)
