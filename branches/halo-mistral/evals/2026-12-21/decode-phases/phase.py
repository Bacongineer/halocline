"""Supply the Release checkout, an empty output location and the arm name."""
from pathlib import Path
import sys
from relink import build, change

root, out, name = sys.argv[1:]
here = Path(__file__).resolve().parent
source = 'src/models/mistral5/model.cpp'
code = (Path(root) / source).read_text()
decode = '    Result decode_window(const model::DecodeRequest& r) override {'
end = '        if (r.row_tokens != nullptr) std::copy(h_picks_, h_picks_ + T, r.row_tokens);'
code = (here / 'phase.inc').read_text() + '\n' + code
code = change(code, decode, decode + '\n        phases::begin();')
code = change(code, end, '        phases::windows.back().end = phases::stamp();\n' + end)
code = change(code, '    ~Session() override {', '    ~Session() override {\n        phases::finish();')
args = ['-lcupti']
build(root, out, name, source, code, args)
