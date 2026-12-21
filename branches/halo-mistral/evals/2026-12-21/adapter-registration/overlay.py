"""Link the corrected test with a previously built PR's own libraries, without writing to that build."""
from hashlib import sha256
from pathlib import Path
import shlex
import subprocess as sp
import sys

source, repo, output = (Path(p).resolve() for p in sys.argv[1:])
build = repo / 'build'
target = 'adapter_builtin_test'
assert sp.check_output(['git', '-C', repo, 'rev-parse', '--show-toplevel'], text=True).strip() == str(repo)
assert 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(repo) in (build / 'CMakeCache.txt').read_text().splitlines()
assert (build / 'build.ninja').is_file() and source.name == target + '.cpp'
commands = sp.check_output(['ninja', '-C', build, '-t', 'commands', target], text=True).splitlines()
compile_args, link_args = [shlex.split(line) for line in commands if target + '.cpp.o' in line]
assert link_args[:2] == [':', '&&'] and link_args[-2:] == ['&&', ':']
link_args = link_args[2:-2]
assert '-DHALO_MODEL_MISTRAL5=1' in compile_args and compile_args[-2:] == ['-c', str(repo / 'tests/model' / source.name)]
obj = compile_args[compile_args.index('-o') + 1]
assert link_args.count(obj) == 1 and link_args[link_args.index('-o') + 1] == target
output.mkdir()
new_obj = str(output / (source.name + '.o'))
for flag, value in [('-o', new_obj), ('-MT', new_obj), ('-MF', new_obj + '.d'), ('-c', str(source))]:
    compile_args[compile_args.index(flag) + 1] = value
link_args[link_args.index(obj)] = new_obj
link_args[link_args.index('-o') + 1] = str(output / target)
index, = [i for i, arg in enumerate(link_args) if arg.startswith('-Wl,--dependency-file=')]
link_args[index] = '-Wl,--dependency-file=' + str(output / 'link.d')
inputs = [build / p for p in link_args if p.endswith('.a') and not Path(p).is_absolute()]
assert build / 'libmodel_mistral5.a' in inputs and build / 'libmodels.a' in inputs
for p in [source, build / 'generated/builtin_models.inc', *inputs]:
    print(sha256(p.read_bytes()).hexdigest(), p)
for args in (compile_args, link_args):
    print(build, shlex.join(args), flush=True)
    result = sp.run(args, cwd=build, capture_output=True, text=True)
    if result.stderr or result.stdout or result.returncode:
        raise RuntimeError((result.returncode, result.stderr, result.stdout))
print(sha256((output / target).read_bytes()).hexdigest(), output / target)
