"""Link the measurement driver against the supplied release model archive and its matching build tree."""
import hashlib
from pathlib import Path
import shlex
import subprocess as sp
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
assert root == Path(sp.check_output(['git', '-C', root, 'rev-parse', '--show-toplevel'], text=True).strip())
b = root / 'build'
assert (b / 'build.ninja').is_file() and 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in (b / 'CMakeCache.txt').read_text()
archive, out = map(Path, sys.argv[1:])
assert out.is_absolute() and not out.exists() and archive.name == 'libmodel_mistral5.a'
target = 'mistral5_sparse_bypass_gpu_test'
assert 'no work to do' in sp.check_output(['ninja', '-C', b, '-n', target], text=True)
commands = sp.check_output(['ninja', '-C', b, '-t', 'commands', target], text=True).splitlines()
cc, = [shlex.split(x) for x in commands if ' -c ' in x and 'sparse_bypass_gpu_test.cpp' in x]
link = shlex.split(commands[-1])
assert link[:2] == [':', '&&'] and link[-2:] == ['&&', ':'] and link.count(archive.name) == 1
obj = cc[cc.index('-o') + 1]
assert link.count(obj) == 1 and link.count('-o') == 1 and (b / link[link.index('-o') + 1]).resolve() == b / target
symbol = '_ZN4halo6models8mistral57kernels20indexer_topk_ws_hostEPKfiliiiPiPvS6_'
assert ' U ' + symbol in sp.check_output(['nm', '-u', archive], text=True)
print('source', root, 'archive', archive, hashlib.sha256(archive.read_bytes()).hexdigest())
print('manifest -o', link[link.index('-o') + 1], 'driver -o', out)
link[link.index(archive.name)] = archive
link[link.index('-o') + 1] = out
link[link.index(obj)] = here / 'quality.cpp'
sp.run([*cc[:cc.index('-MD')], '-Werror', '-Wl,--wrap=' + symbol,
        *(x for x in link[3:-2] if not str(x).startswith('-Wl,--dependency-file='))], cwd=b, check=True)
out.chmod(0o500)
print('quality', hashlib.sha256(out.read_bytes()).hexdigest())
