"""Generate Tekken inputs or convert scored FP32 rows to a local Mistral reference."""
import hashlib
import json
from pathlib import Path
import runpy
import struct
import sys

import numpy as np

VOCAB = 262144
WIDTH = 128
CHUNKS = 50
FIRST = WIDTH // 2
ROWS = WIDTH - 1 - FIRST
PROMPTS = {
    'conv': 'A friend is starting to cook. Give three practical tips for making soup in about 80 words.',
    'struct': 'Write all integers from 101 through 164, separated by commas. No other text.',
    'prose': 'Explain why the sky turns red near sunset to a curious reader. Use about 120 words.',
}


def fixtures(pack, out):
    review = runpy.run_path('evals/2026-12-29/nemochonk-review/answers.py')
    tok = review['load_tokenizer'](pack)
    out.mkdir()
    for name, prompt in PROMPTS.items():
        tokens = (tok.encode(review['PREFIX'], parse_special=True) + tok.encode(prompt) +
                  tok.encode(review['TAIL'], parse_special=True))
        (out / (name + '.ids')).write_text(','.join(map(str, tokens)) + '\n')
    files = ['README.md', 'CONTRIBUTING.md', 'docs/model-file.md', 'docs/testing.md']
    tokens = tok.encode('\n'.join(Path(p).read_text() for p in files))
    n = 2 * CHUNKS * (WIDTH - 1)
    assert len(tokens) >= n and min(tokens) >= 0 and max(tokens) < VOCAB
    chunks = np.ones((2 * CHUNKS, WIDTH), dtype='<i4')
    chunks[:, 1:] = np.array(tokens[:n]).reshape(-1, WIDTH - 1)
    assert len(np.unique(chunks, axis=0)) == len(chunks)
    for i, part in enumerate(np.split(chunks, 2)):
        part.tofile(out / f'part{i}.i32')
    for path in sorted(out.iterdir()):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)


def convert(ids, logits, dest):
    writer = runpy.run_path('branches/halo-mistral/scripts/kld_from_logits.py')
    raw = np.memmap(logits, dtype='<f4', mode='r').reshape(CHUNKS * ROWS, VOCAB)
    tokens = np.fromfile(ids, dtype='<i4').reshape(CHUNKS, WIDTH)
    with dest.open('xb') as f:
        f.write(struct.pack('<8sIii', b'_logits_', WIDTH, VOCAB, CHUNKS))
        f.write(tokens.tobytes())
        for row in raw:
            assert np.isfinite(row).all()
            scale, low, q = writer['quant_row'](row, VOCAB)
            assert scale > 0 and q[row.argmax()] == q.max()
            f.write(struct.pack('<ff', scale, low))
            f.write(q.astype('<u2', copy=False).tobytes())
    assert dest.stat().st_size == writer['base_bytes'](WIDTH, VOCAB, CHUNKS, FIRST)
    with dest.open('rb') as f:
        print(hashlib.file_digest(f, 'sha256').hexdigest(), dest.name)


def score(ids_dir, *paths):
    assert len(paths) == 2
    blocks = []
    for part, path in enumerate(paths):
        tokens = np.fromfile(ids_dir / f'part{part}.i32', dtype='<i4').reshape(CHUNKS, WIDTH)
        a = np.loadtxt(path, delimiter='\t')
        assert a.shape == (CHUNKS * ROWS, 10) and np.isfinite(a).all()
        assert np.array_equal(a[:, 0], np.repeat(np.arange(CHUNKS), ROWS))
        assert np.array_equal(a[:, 1], np.tile(np.arange(FIRST, WIDTH - 1), CHUNKS))
        assert np.array_equal(a[:, 2], tokens[:, FIRST + 1:].ravel())
        assert np.array_equal(a[:, 6], a[:, 7] == a[:, 8])
        blocks.append(a)
    a = np.concatenate(blocks)
    print(json.dumps(dict(rows=len(a), ppl=np.exp(a[:, 3].mean()), reference_ppl=np.exp(a[:, 4].mean()),
                          kl=a[:, 5].mean(), p99=np.percentile(a[:, 5], 99), top1=a[:, 6].mean())))


if __name__ == '__main__':
    assert __debug__
    {'fixtures': fixtures, 'convert': convert, 'score': score}[sys.argv[1]](*map(Path, sys.argv[2:]))
