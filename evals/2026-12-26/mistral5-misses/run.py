"""Build the same-pool comparison. Pass the directory of control objects and a new output directory."""
import hashlib
import json
from pathlib import Path
import subprocess as sp
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
assert str(root) == sp.check_output(['git', '-C', root, 'rev-parse', '--show-toplevel'], text=True).strip()
build = root / 'build'
assert (build/'build.ninja').is_file() and 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in (build/'CMakeCache.txt').read_text()
control, dest = map(Path, sys.argv[1:])
dest.mkdir()
sys.path.insert(0, str(root / 'tools'))
from model_file import ModelFile

pack = ModelFile(str(root/'models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.halo'))
layout = json.loads(pack.read('experts.layout'))
seen = set()
with (dest/'inputs').open('x') as out:
    for layer in layout['layers']:
        if layer['kind'] != 'target':
            continue
        pair = tuple(layer[k]['type_id'] for k in ('w1', 'w2'))
        if pair in seen:
            continue
        seen.add(pair)
        widths = [layer[k]['bytes']//12288 for k in ('w1', 'w2')]
        assert sum(widths)*12288 == layer['blob_bytes'] == layer['expert_offset_stride']
        print(*pair, *widths, pack.section('experts')[0] + layer['offset'], file=out)
assert len(seen) == 7

pool = build/'CMakeFiles/model_mistral5.dir/src/models/mistral5/cpu_expert.cpp.o'
assert pool.read_bytes() == (control/pool.name).read_bytes()
obj = build/'CMakeFiles/kernels_cpu.dir/src/kernels/cpu/iq_avx512.cpp.o'
objects = []
for key, src in [('original', control/obj.name), ('candidate', obj)]:
    symbols = sp.check_output(['nm', '-g', '--defined-only', src], text=True).splitlines()
    rename = []
    for line in symbols:
        _, kind, name = line.split()
        assert kind == 'T'
        if '10iq512_rowsE' in name:
            rename += ['--redefine-sym', name+'='+key+'_rows']
        elif key == 'original':
            rename += ['--localize-symbol', name]
    assert rename.count('--redefine-sym') == 1
    path = dest/(key+'.o')
    sp.run(['objcopy', *rename, src, path], check=True)
    objects.append(path)
    print(key, hashlib.sha256(src.read_bytes()).hexdigest())
exe = dest/'misses'
print('source', root, 'link directory', Path.cwd(), '-o', exe)
sp.run(['c++', '-std=c++20', '-O3', '-Wall', '-Wextra', '-Werror', '-I', root/'include', '-I', root/'src',
        here/'misses.cpp', here/'paired.cpp', pool, *objects, build/'libkernels_cpu.a', build/'libggml_quants.a',
        '-pthread', '-o', exe], check=True)
print('Use inputs on stdin. Arguments: PACK row|pool 144 96 OUTPUT. CPUs: row 8, pool 2-7,10-15.')
