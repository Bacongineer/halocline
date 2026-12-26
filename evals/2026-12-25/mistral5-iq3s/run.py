"""Run python3 -B evals/2026-12-25/mistral5-iq3s/run.py from the repository root. No GPU or engine load."""
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
root = here.parents[2]
base = '7d6b8db528ccabd218eddb337eda7d52f4cdc2af'
source = Path('src/kernels/cpu/iq_avx512.cpp')
assert root == Path(subprocess.check_output(['git', '-C', root, 'rev-parse', '--show-toplevel'], text=True).strip())
sys.path.insert(0, str(root / 'tools'))
from model_file import ModelFile

pack = ModelFile(str(next((root / 'models').glob('*IQ3_S.halo'))))
layer = json.loads(pack.read('experts.layout'))['layers'][0]
assert [layer[k]['type_id'] for k in ('w1', 'w2')] == [21, 18]
assert [layer[k]['bytes'] for k in ('w1', 'w2')] == [1351680, 1204224]
assert layer['expert_offset_stride'] == layer['blob_bytes'] == 2555904
offset = pack.section('experts')[0] + layer['offset']
print(Path(pack.path).name, 'offset', offset, '144 experts, 1 thread, CPU 8')
print(next(line for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')))
print('GCC', subprocess.check_output(['c++', '-dumpfullversion'], text=True).strip(), 'control', base)
flags = ['c++', '-std=c++20', '-O3', '-Wall', '-Wextra', '-Werror', '-I', root / 'include']
isa = '-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi -mf16c -mfma -mbmi2'.split()
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    old = subprocess.check_output(['git', '-C', root, 'show', f'{base}:{source}'])
    for name, code in [('control', old), ('cpu', (root / source).read_bytes())]:
        print(name, hashlib.sha256(code).hexdigest())
        rename = ['-Dcpu=control'] if name == 'control' else []
        subprocess.run([*flags, *isa, *rename, '-DNDEBUG', '-x', 'c++', '-c', '-', '-o', work / f'{name}.o'],
                       input=code, check=True)
    exe = work / 'rows'
    subprocess.run([*flags, here / 'rows.cpp', work / 'control.o', work / 'cpu.o', '-o', exe], check=True)
    result = subprocess.check_output(['taskset', '-c', '8', exe, pack.path, str(offset)], text=True)
print('Bitwise parity: W1 and W2, 1..8 tokens. Microseconds per expert, ABBA x 3.')
print('type tokens samples | median A B | time change')
assert len(result.splitlines()) == 6
for line in result.splitlines():
    ty, nt, *samples = line.split()
    assert len(samples) == 12
    a, b = [median(float(t) for i, t in enumerate(samples) if 'ABBA'[i % 4] == arm) for arm in 'AB']
    print(line, f'| {a:.2f} {b:.2f} | {b / a - 1:+.1%}')
