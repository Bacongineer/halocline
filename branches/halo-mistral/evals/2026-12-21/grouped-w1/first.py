"""Supply the unpack-clocks directory and a fresh build directory. Move the FFN measurement after W1 and W2."""
from pathlib import Path
import subprocess
import sys

src, out = map(Path, sys.argv[1:])
subprocess.run([sys.executable, Path(__file__).with_name('prepare.py'), src, out], check=True)
source = out / 'unpack-standalone'
assert source.is_symlink()
text = (source / 'micro139.cpp').read_text()
source.unlink()
source.mkdir()
start = text.index('    measure("ffn"')
end = text.index('    std::vector<float> before', start)
ffn = text[start:end]
assert ffn.count('mxfp4_expert_ffn(') == 1
text = text[:start] + '    ' + ffn.splitlines()[1].strip() + '\n' + text[end:]
marker = '    FILE* out = std::fopen('
assert text.count(marker) == 1
(source / 'micro139.cpp').write_text(text.replace(marker, ffn + marker))
checker = (src / 'check139.py').read_text()
old = "{'ffn': 33423360, 'w1_group': 16711680, 'w2_group': 16711680}"
new = "{'w1_group': 16711680, 'w2_group': 16711680, 'ffn': 33423360}"
assert checker.count(old) == 1
(out / 'score.py').write_text(checker.replace(old, new))
