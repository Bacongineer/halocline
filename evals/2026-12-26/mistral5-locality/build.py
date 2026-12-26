"""Build the miss replay from the control and candidate sources and AVX-512 objects."""
from pathlib import Path
import hashlib
import shlex
import subprocess as sp
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
build = root / 'build'
control = '23216ab5d631625c3b7635757d1149e373a329a3'
assert str(root) == sp.check_output(['git', '-C', root, 'rev-parse', '--show-toplevel'], text=True).strip()
assert (build/'build.ninja').is_file() and 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in (build/'CMakeCache.txt').read_text()
base, dest = map(Path, sys.argv[1:])
assert base.is_absolute() and dest.is_absolute()
dest.mkdir()
source = 'src/models/mistral5/cpu_expert.cpp'
old = sp.check_output(['git', '-C', root, 'show', control + ':' + source], text=True)
new = (root/source).read_text()


def split(text):
    i = text.index('void native_w1_task(')
    j = text.index('void native_w2_task(', i)
    return text[:i], text[i:j], text[j:]


_, original, after = split(old)
left, current, right = split(new)
assert after == right and left.endswith('HALO_TARGET_AVX512 ')
call = 'native_w1_task(native_fmt, job, row, row + tiles.w1, s.wrow.data());'
assert right.count(call) == 1
branch = '(::arm < 2 ? control_w1 : native_w1_task)'
combined = ('extern int arm;\n' + left + original.replace('native_w1_task', 'control_w1') +
            'HALO_TARGET_AVX512 ' + current +
            right.replace(call, call.replace('native_w1_task', branch)))
commands = sp.check_output(['ninja', '-C', build, '-t', 'commands', 'halocline'], text=True).splitlines()
cc, = [shlex.split(l) for l in commands if ' -c ' in l and str(root/source) in l]
assert Path(cc[cc.index('-o') + 1]).name == 'cpu_expert.cpp.o'
obj = dest/'pool.o'
print('source', root, 'cwd', build, 'manifest -o', cc[cc.index('-o') + 1], 'fixture -o', obj)
sp.run([*cc[:cc.index('-MD')], '-I', (root/source).parent, '-Werror', '-x', 'c++', '-c', '-', '-o', obj],
       cwd=build, input=combined, text=True, check=True)
objects = [obj]
current_iq = build/'CMakeFiles/kernels_cpu.dir/src/kernels/cpu/iq_avx512.cpp.o'
for label, src in [('control', base/current_iq.name), ('candidate', current_iq)]:
    symbols = sp.check_output(['nm', '-g', '--defined-only', src], text=True).splitlines()
    rename = []
    for line in symbols:
        _, kind, name = line.split()
        assert kind == 'T'
        if '10iq512_rowsE' in name:
            rename += ['--redefine-sym', name+'='+label+'_rows']
        elif label == 'control':
            rename += ['--localize-symbol', name]
    assert rename.count('--redefine-sym') == 1
    output = dest/(label+'.o')
    sp.run(['objcopy', *rename, src, output], check=True)
    objects.append(output)
    print(label, hashlib.sha256(src.read_bytes()).hexdigest())
exe = dest/'replay'
print('link directory', build, '-o', exe)
sp.run(['c++', '-std=c++20', '-O3', '-Wall', '-Wextra', '-Werror', '-I', root/'include', '-I', root/'src',
        here/'pool.cpp', *objects, 'libkernels_cpu.a', 'libggml_quants.a', '-pthread', '-o', exe], cwd=build, check=True)
print('Replay SHA-256', hashlib.sha256(exe.read_bytes()).hexdigest())
