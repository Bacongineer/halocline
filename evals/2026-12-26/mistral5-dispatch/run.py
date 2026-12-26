"""Compare the planner and worker pool. Arguments: control object directory, new result directory."""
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
assert 'no work to do' in sp.check_output(['ninja', '-C', build, '-n', 'mistral5_device_moe_gpu_test',
                                           'mistral5_colmajor_down_test'], text=True)
base, work = map(Path, sys.argv[1:])
work.mkdir()
control = '1c5f6adf724dfb5c1855949de654d113da34ec3b'
model = build / 'CMakeFiles/model_mistral5.dir/src/models/mistral5'
cuda = Path('/opt/cuda/targets/x86_64-linux')
pack = next((root / 'models').glob('*IQ3_S.halo'))
pool = here.parent / 'mistral5-workers' / 'pool.cpp'
header = 'src/models/mistral5/cpu_expert.hpp'


def old(path):
    return sp.check_output(['git', '-C', root, 'show', f'{control}:{path}'], text=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


(work / header).parent.mkdir(parents=True)
(work / header).write_text(old(header))
print('A', control, 'B candidate', pack.name)
print(sp.check_output(['nvidia-smi', '--query-gpu=name,power.limit', '--format=csv,noheader'], text=True).strip())
print('GPU: median microseconds per plan. 7 x 256 calls. CPU mailbox in mapped RAM.')
print('CPU: Ryzen 9 7950X3D, 11 workers and caller, CPUs 2-7,10-15. 128 rotating experts, one row per group.')
print('CPU: 30 warmups and 240 samples per count. Median/p95/p99 microseconds including task assembly.')
for name, obj in [('plan', model / 'kernels/mxfp4_group.cu.o'), ('pool', model / 'cpu_expert.cpp.o')]:
    for arm in 'AB':
        path = base / obj.name if arm == 'A' else obj
        program = work / (name + arm)
        flags = ['c++', '-std=c++20', '-Wall', '-Wextra', '-Werror', '-O3', '-I', root / 'include']
        print(name, arm, digest(path), '-o', program)
        if name == 'plan':
            sp.run([*flags, '-isystem', cuda / 'include', here / 'plan.cpp', path, cuda / 'lib/libcudart.so',
                    cuda / 'lib/libcublas.so', '-o', program], check=True)
        else:
            source = old(pool.relative_to(root)) if arm == 'A' else pool.read_text()
            start = '            const auto start = Clock::now();\n'
            loop = '        for (int i = -30; i < 240; ++i) {\n'
            assert source.count(start) == source.count(loop) == 1
            source = source.replace(start, '').replace(loop, loop + start)
            include = work / 'src' if arm == 'A' else root / 'src'
            sp.run([*flags, '-DCANDIDATE', '-I', include, '-x', 'c++', '-', '-x', 'none', path,
                    build / 'libkernels_cpu.a', build / 'libggml_quants.a', '-pthread', '-o', program],
                   input=source, text=True, check=True)
    times = {}
    order = 'ABBA' * (2 if name == 'plan' else 4)
    print(name, order)
    for i, arm in enumerate(order):
        program = work / (name + arm)
        dest = work / f'{name}{i}.bin'
        args = [program, dest] if name == 'plan' else ['taskset', '-c', '2-7,10-15', program, pack, '4357881856', dest]
        lines = sp.check_output(args, text=True, timeout=30).splitlines()
        if i == 0:
            expected = digest(dest)
            print('Output', expected, dest.stat().st_size, 'bytes')
        assert dest.stat().st_size and digest(dest) == expected
        assert len(lines) == (16 if name == 'plan' else 6)
        for line in lines:
            k, *values = line.split()
            row = times.setdefault(k, [])
            assert len(row) == i and len(values) == (1 if name == 'plan' else 3)
            row.append(list(map(float, values)))
    for key, row in times.items():
        a, b = [[median(values[j] for values, who in zip(row, order, strict=True) if who == arm)
                 for j in range(len(row[0]))] for arm in 'AB']
        print(key, *['/'.join(map(str, s)) for s in row], '|', *[round(t, 4) for t in a], '->',
              *[round(t, 4) for t in b], f'({b[0]/a[0]-1:+.1%})')
