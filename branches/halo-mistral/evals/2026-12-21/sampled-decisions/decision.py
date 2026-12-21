"""Supply the Release checkout, an empty output location and the arm name. For SYNC append the barrier object path."""
from pathlib import Path
import sys
from relink import build, change

root, out, name, *args = sys.argv[1:]
here = Path(__file__).resolve().parent
source = 'src/models/mistral5/model.cpp'
code = (Path(root) / source).read_text()
end = '        if (r.row_tokens != nullptr) std::copy(h_picks_, h_picks_ + T, r.row_tokens);'
assert name in ('decisionREF', 'decisionSYNC', 'decisionNEW') and len(args) == int(name == 'decisionSYNC')
code = change(code, end, (here / 'decision.inc').read_text() + end)
line = '            conf[k] = std::exp(row[3]);'
code = change(code, line, line + '\n            std::fprintf(stderr, "DRAFT %d %d %a %a\\n", k, id, (double)row[3], (double)conf[k]);')
if args:
    obj = Path(args[0]).resolve()
    assert obj.name == 'ops.cu.o'
    orig = (Path(root) / 'src/models/mistral5/kernels/ops.cu').read_text()
    store = '    for (int j = tid; j < kk; j += 256) probs[j] = ss[j] * inv;'
    assert obj.with_suffix('').read_text() == change(orig, store, store + '\n    __syncthreads();')
    args = [str(obj)]

build(root, out, name, source, code, args)
