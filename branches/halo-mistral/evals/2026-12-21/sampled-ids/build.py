"""Build an ID-recording client and a barrier-only diagnostic outside the checkout."""
from pathlib import Path
import hashlib, json, shlex, subprocess as sp, sys

out = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
b = root / 'build'
assert sp.check_output(['git','-C',root,'rev-parse','--show-toplevel','HEAD'],text=True).splitlines() == [str(root),'9fba0bbf73f2f3af5b0f026a02dcf7ffa3e5b930']
assert not sp.check_output(['git','-C',root,'status','--porcelain'])
assert (b/'build.ninja').is_file() and 'CMAKE_HOME_DIRECTORY:INTERNAL='+str(root) in (b/'CMakeCache.txt').read_text().splitlines()
commands = sp.check_output(['ninja','-C',b,'-t','commands','halocline','halocline-bench'],text=True).splitlines()

def run(args):
    print(shlex.join(args), flush=True)
    p = sp.run(args, cwd=b, capture_output=True, text=True)
    print(p.stdout, p.stderr, flush=True)
    p.check_returncode()
    assert not p.stderr and 'warning' not in p.stdout.lower()

def single(text, old, new):
    assert text.count(old) == 1 and new not in text
    return text.replace(old,new)

def relink(target, source, archive, edits):
    src = root/source
    text = src.read_text()
    for a, z in edits:
        text = single(text,a,z)
    changed = out/src.name
    obj = str(changed)+'.o'
    exe = out/target
    assert not any(p.exists() for p in [changed,Path(obj),exe])
    with changed.open('x') as f: f.write(text)
    cc, = [shlex.split(l) for l in commands if ' -c '+str(src) in l]
    assert cc[0]=='ccache' and cc[cc.index('-c')+1]==str(src)
    cc = cc[1:cc.index('-MD')] + cc[cc.index('-MF')+2:]
    cc[cc.index('-c')+1] = str(changed)
    cc[cc.index('-o')+1] = obj
    run(cc)
    ld, = [shlex.split(l) for l in commands if ' -o bin/'+target+' ' in l]
    assert ld[:2]==[':','&&'] and ld[-2:]==['&&',':'] and (b/ld[ld.index('-o')+1]).resolve()==b/'bin'/target
    ld = [x for x in ld[2:-2] if not x.startswith('-Wl,--dependency-file=')]
    ld[ld.index('-o')+1] = str(exe)
    ld.insert(ld.index(archive),obj)
    run(ld)
    print(target, hashlib.sha256(exe.read_bytes()).hexdigest(),flush=True)

relink('halocline-bench','src/program/engine_session.cpp','libengine_session.a',[
    ('    if (!write_all(msg))', '    std::string tokens;\n    if (!write_all(msg))'),
    ('            if (d.first_token_s < 0)', '            tokens += line + "\\n";\n            if (d.first_token_s < 0)'),
    ('            d.wall_s = secs(t0, Clock::now());','            d.wall_s = secs(t0, Clock::now());\n            std::fprintf(stderr, "%s%s\\n", tokens.c_str(), line.c_str());')])
store = '    for (int j = tid; j < kk; j += 256) probs[j] = ss[j] * inv;'
relink('halocline','src/models/mistral5/kernels/ops.cu','libmodel_mistral5.a',[(store,store+'\n    __syncthreads();')])
