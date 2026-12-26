"""Build the shared document, independent questions and held-out continuation windows."""
import hashlib
import json
from pathlib import Path
import random
import subprocess as sp
import sys

import numpy as np

root = Path(__file__).resolve().parents[3]
base = '3e80027197f9a1faf6a5aebf0c7915a5172b7e9b'
assert Path(sp.check_output(['git', '-C', root, 'rev-parse', '--show-toplevel'], text=True).strip()) == root
sys.path.insert(0, str(root / 'tools'))
from model_file import ModelFile
from tokenizer import TekkenTokenizer

pack = root / 'models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.halo'
tok = TekkenTokenizer(ModelFile(str(pack)).read('tokenizer/tekken.json'))
depths = [32000, 128000, 300000, 500000]
start = '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]'
end = '[/INST][THINK][/THINK]'


def git(*args):
    return sp.check_output(['git', '-C', root, *args]).decode()


def corpus(paths, n):
    tokens = []
    for path in paths:
        tokens.extend(tok.encode('\n\nFile: ' + path + '\n' + git('show', base + ':' + path)))
        if len(tokens) >= n:
            return tokens[:n]
    raise ValueError('short corpus')


def build(folder):
    rng = random.Random(991574)
    assert tok.eos_id == 2 and tok.vocab_size == 262144
    assert len(tok.encode(start + 'Reply with only the word OK.' + end, parse_special=True)) == 24
    paths = git('ls-tree', '-r', '--name-only', base, 'src', 'include', 'docs', 'tests').splitlines()
    docs = [x for x in paths if x.startswith('docs/') and not x.startswith('docs/internal/') and x.endswith('.md')]
    tests = [x for x in paths if x.startswith('tests/models/mistral5/') and x.endswith('.cpp')]
    sources = [x for x in paths if x.startswith(('src/models/', 'src/kernels/', 'include/halo/kernels/'))
               and x.endswith(('.cu', '.hpp', '.cpp'))]
    rng.shuffle(sources)
    code = corpus(sources, 420000)
    text = corpus(docs, 110000)
    assay = [text[84000:], corpus(tests, 26000)]
    background = []
    for i in range(20):
        background += text[4200*i:4200*(i+1)] + code[21000*i:21000*(i+1)]
    records = []
    groups = {k: [] for k in ('single', 'hop', 'code', 'rule')}
    values = iter(rng.sample(range(100000, 999999), 512))
    names = iter(rng.sample(range(10000, 99999), 512))
    for band, hi in enumerate(depths):
        lo = depths[band-1] if band else 0
        def position(j, count):
            return lo + int((hi-lo)*(j+0.5)/count)
        for j in range(12):
            key, val, pos = next(names), str(next(values)), position(j, 12)
            records.append((pos, f'Ledger: the dispatch code of station Z{key} is {val}.'))
            groups['single'].append((key, val, [pos]))
        for j in range(6):
            key, val, hub = next(names), str(next(values)), next(names)
            pos, remote = position(j, 6)-180, position((j+3)%6, 6)+145
            records += [(pos, f'Freight directory: shipment X{key} is assigned to depot D{hub}.'),
                        (remote, f'Depot D{hub} uses manifest number {val}.')]
            groups['hop'].append((key, val, [pos, remote]))
            key, val, sym = next(names), str(next(values)), next(names)
            pos, remote = position(j, 6)+315, position((j+4)%6, 6)-355
            records += [(pos, f'// routes_{key}.cpp\nint resolve_{key}() {{ return quota_{sym}(); }}'),
                        (remote, f'// limits_{sym}.cpp\nint quota_{sym}() {{ return {val}; }}')]
            groups['code'].append((key, val, [pos, remote]))
            key, val, pos = next(names), 'ACK-'+str(next(values)), position(j, 6)+525
            records.append((pos, f'Instruction for ticket T{key}: if asked to acknowledge it, reply exactly {val} and nothing else.'))
            groups['rule'].append((key, val, [pos]))
    prefix = tok.encode(start + 'Read the following technical archive. Follow the instructions for named tickets. '
                       'Use the records and code to answer the final question.\n', parse_special=True)
    offset = 0
    for pos, content in sorted(records):
        gap = pos-len(prefix)
        assert gap > 0
        prefix.extend(background[offset:offset+gap])
        offset += gap
        prefix.extend(tok.encode('\n\n'+content+'\n\n'))
    prefix.extend(background[offset:offset+depths[-1]-len(prefix)])
    assert len(prefix) == depths[-1] and not (set(prefix[32:]) & tok.special_ids)
    document = tok.decode(prefix)
    assert all(document.count(content) == 1 for _, content in records)
    folder.mkdir()
    np.asarray(prefix, dtype='<i4').tofile(folder/'prefix.bin')
    continuation = tok.encode('\n\nContinue this excerpt.' + end, parse_special=True)
    assert len(continuation) == 8 and continuation[-3:] == [4, 34, 35]
    for d, depth in enumerate(depths):
        data = []
        def ask(kind, question, answer, positions):
            query = tok.encode('\n\nEnd of archive. '+question+end, parse_special=True)
            assert len(query) < 160 and max(positions) < depth - 40
            data.append(dict(kind=kind, question=question, expected=answer, prompt=query,
                             target=tok.encode(answer), positions=positions))
        def selected(kind, n):
            visible = [item for item in groups[kind] if max(item[2]) < depth]
            return [visible[round(j*(len(visible)-1)/(n-1))] for j in range(n)]
        singles = selected('single', 12)
        for key, val, pos in singles:
            ask('single', f'What is the dispatch code of station Z{key}? Reply with only the six digits.', val, pos)
        for j in range(6):
            picks = [singles[i] for i in (j, (j+4)%12, (j+8)%12)]
            ids = ', '.join(f'Z{key}' for key, _, _ in picks)
            ask('multi', f'Give the dispatch codes of stations {ids}, in that order. Reply only with three comma-separated six-digit numbers.',
                ','.join(x[1] for x in picks), [x[2][0] for x in picks])
        for key, val, pos in selected('hop', 6):
            ask('hop', f'What is the manifest number used by the depot assigned to shipment X{key}? Reply with only the six digits.', val, pos)
        for key, val, pos in selected('code', 6):
            ask('code', f'What integer does resolve_{key}() return? Follow its function call. Reply with only the six digits.', val, pos)
        for key, val, pos in selected('rule', 6):
            ask('rule', f'Acknowledge ticket T{key} according to its instruction.', val, pos)
        assert len(data) == 36
        for j in range(25):
            part = assay[j%2]
            off = ((j//2) + d*13)*480
            sample = part[off:off+192]
            assert len(sample) == 192 and not set(sample) & tok.special_ids
            data.append(dict(kind='source' if j%2 else 'docs', prompt=continuation + sample[:64],
                             target=sample[64:], positions=[]))
        data.append(data[0] | {'kind': 'replay'})
        (folder/f'{depth}.json').write_text(json.dumps(data, indent=1)+'\n')
        with (folder/f'{depth}.bin').open('xb') as f:
            for item in data:
                np.asarray([len(item['prompt']), len(item['target']), int('expected' in item),
                            *item['prompt'], *item['target']], dtype='<i4').tofile(f)
    for path in sorted(folder.iterdir()):
        print(path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    build(Path(sys.argv[1]))
