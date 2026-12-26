"""Paired answer and full-vocabulary scoring. Arguments: raw data directory and result directory."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from fixture import base, depths, pack, tok

arms = ('bf16', 'fp8')
record = np.dtype([('pick', '<i4'), ('selection', '<i4', (8, 2048)), ('logits', '<f4', (262144,))])


def answer(text, item):
    text = text.strip()
    if item['kind'] == 'multi':
        text = re.sub(r'\s*,\s*', ',', text)
    return text == item['expected']


def read(stream, position, digest):
    values = np.fromfile(stream, record, 1)
    assert len(values) == 1
    digest.update(values)
    row = values[0]
    assert np.isfinite(row['logits']).all() and row['logits'].argmax() == row['pick']
    sel = row['selection']
    assert (sel >= 0).all() and (sel < position).all()
    assert (np.diff(np.sort(sel, axis=-1), axis=-1) > 0).all()
    return row


def reply(stream, first, item, digest):
    rest = np.fromfile(stream, '<i4', 63)
    digest.update(rest)
    ids = [int(first), *rest.tolist()]
    assert 1 <= len(ids) <= 64 and all(0 <= t < 262144 and t != 2 for t in ids[:-1])
    assert ids[-1] == 2 or (0 <= ids[-1] < 262144 and len(ids) == 64)
    stop = ids[-1] == 2
    text = tok.decode(ids[:-1] if stop else ids, special_token_policy='keep')
    numbers = r'(?<!\d)\d{6}(?!\d)'
    payload = re.findall(numbers, item['expected'])
    assert len(payload) == (3 if item['kind'] == 'multi' else 1)
    return dict(text=text, tokens=len(ids), stop=stop, correct=stop and answer(text, item),
                numbers=stop and re.findall(numbers, text) == payload)


def logprob(v):
    x = v.astype(np.float64)
    x -= x.max()
    x -= np.log(np.exp(x).sum())
    return x


# Disjoint offsets keep the eight layer intersections separate.
offset = np.arange(8, dtype=np.int32)[:, None] * 510000


def row_scores(a, b, target):
    p, q = logprob(a['logits']), logprob(b['logits'])
    kl = np.sum(np.exp(p) * (p - q))
    assert np.isfinite(kl) and kl > -1e-10
    x, y = [v['selection'] + offset for v in (a, b)]
    overlap = np.isin(x, y, assume_unique=True, kind='sort').mean(axis=1)
    return [-p[target], -q[target], kl, a['pick'] == b['pick'], *overlap]


def score_case(raw, depth, i, item, digests):
    name = f'{depth}-{i}.bin'
    greedy = 'expected' in item
    if not greedy:
        assert item['prompt'][-67:-64] == [4, 34, 35] and len(item['target']) == 128
    targets = item['target'][:1] if greedy else item['target']
    scores, answers = [], []
    with (raw / 'bf16' / name).open('rb') as ref, (raw / 'fp8' / name).open('rb') as trial:
        for j, target in enumerate(targets):
            position = depth + len(item['prompt']) + j
            rows = [read(stream, position, digests[k]) for k, stream in zip(arms, (ref, trial))]
            scores.append(row_scores(*rows, target))
        for k, stream, row in zip(arms, (ref, trial), rows):
            size = len(scores) * record.itemsize
            if greedy:
                answers.append(reply(stream, row['pick'], item, digests[k]))
                size += (answers[-1]['tokens'] - 1) * 4
            assert os.fstat(stream.fileno()).st_size == size
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return np.asarray(scores), answers


def interval(v):
    rng = np.random.default_rng(9213)
    draws = rng.choice(v, (10000, len(v))).mean(axis=1)
    return np.quantile(np.expm1(draws)*100, [.025, .975])


def run_log(raw, arm):
    logs, sequence = [], []
    for path in sorted((raw / arm).glob('*.out')):
        lines = path.read_text().splitlines()
        assert lines[0].startswith('ready ' + arm + ' ') and lines[-1].split()[0] in ('pause', 'complete')
        logs.extend(lines)
        for line in lines:
            event, *fields, seconds = line.split()
            assert float(seconds) > 0
            sequence.append((event, *map(int, fields[1:] if event == 'ready' else fields)))
    assert sequence[0] == ('ready', 0, 0, 0) and sequence[-1] == ('complete', 4, 500000, 0)
    assert [row[1] for row in sequence if row[0] == 'depth'] == depths
    return sequence, logs


def report(raw, dest):
    prefix = hashlib.sha256((raw / 'input/prefix.bin').read_bytes()).hexdigest()
    runs = [run_log(raw, arm) for arm in arms]
    assert runs[0][0] == runs[1][0], 'different session, prefill or checkpoint boundaries'
    digests = {arm: hashlib.sha256() for arm in arms}
    summaries = [f'Mistral 5 IQ3_S {pack.name} source {base}', f'Prefix SHA-256 {prefix}',
                 'One reused technical archive. Fixed placement, no MTP, one decode row. BF16 is the reference.',
                 'Each assistant continuation uses 64 seed tokens and 128 teacher-forced targets. KL in nats: BF16 || FP8.',
                 'Percentile intervals resample paired excerpts, not tokens or independent long prefixes.',
                 'Selection overlap is the fraction of 2048 positions also selected by the other arm, averaged over eight layers.',
                 'Exact answers ignore outer whitespace and whitespace around commas. Length finishes count as failures.',
                 'The numbers check requires exactly the expected sequence of six-digit numbers, regardless of surrounding text.']
    exact, metrics, paired = [], [], []
    for depth in depths:
        cases = json.loads((raw / 'input' / f'{depth}.json').read_text())
        assert len(cases) == 62 and (cases[0] | {'kind': 'replay'}) == cases[-1]
        for arm in arms:
            assert (raw / arm / f'{depth}-0.bin').read_bytes() == (raw / arm / f'{depth}-61.bin').read_bytes()
        for i, item in enumerate(cases[:-1]):
            scores, answers = score_case(raw, depth, i, item, digests)
            kind = item['kind']
            if answers:
                assert all(not v['correct'] or v['numbers'] for v in answers)
                exact.append(dict(depth=depth, case=i, kind=kind, question=item['question'], expected=item['expected'],
                                  positions=item['positions'], bf16=answers[0], fp8=answers[1]))
            else:
                paired.append((depth, kind, scores))
            for j, line in enumerate(scores):
                metrics.append([depth, i, kind, j, *line])
        assert len([p for p in paired if p[0] == depth]) == 25
        print('scored', depth, flush=True)
    for ds in [[d] for d in depths] + [depths[2:]]:
        summaries += ['', 'Prefix ' + '+'.join(map(str, ds))]
        rows = [r for r in exact if r['depth'] in ds]
        summaries.append('Task n BF16 FP8 both BF16-only FP8-only neither')
        for kind in ['single', 'multi', 'hop', 'code', 'rule', 'all']:
            group = [r for r in rows if kind == 'all' or r['kind'] == kind]
            a = np.array([r['bf16']['correct'] for r in group])
            b = np.array([r['fp8']['correct'] for r in group])
            assert len(group) == len(ds) * {'single':12, 'all':36}.get(kind, 6)
            summaries.append(' '.join(map(str, [kind, len(group), a.sum(), b.sum(), (a&b).sum(),
                                                (a&~b).sum(), (b&~a).sum(), (~a&~b).sum()])))
        for arm in arms:
            clipped = sum(not r[arm]['stop'] for r in rows)
            numbers = sum(r[arm]['numbers'] for r in rows)
            summaries.append(f'{arm} length finishes {clipped}, numbers {numbers}/{len(rows)}')
        qa = np.array([r[4:] for r in metrics if r[0] in ds and r[2] not in ('docs','source')])
        summaries.append(f'First answer row: KL {qa[:,2].mean():.6f}, top-1 {qa[:,3].mean():.2%}, overlap {qa[:,4:].mean():.2%}')
        for kind in ('docs', 'source', 'combined'):
            chunks = np.stack([s for d, k, s in paired if d in ds and (k == kind or kind == 'combined')])
            nll = chunks[:, :, :2].mean(axis=(0, 1))
            delta = np.diff(chunks[:, :, :2], axis=2).mean(axis=(1, 2))
            a, b = np.exp(nll)
            lo, hi = interval(delta)
            kl = chunks[:, :, 2]
            summaries.append(f'{kind} {kl.size} rows PPL {a:.4f} -> {b:.4f} ({b/a-1:+.3%}) 95% [{lo:+.3f}%, {hi:+.3f}%] '
                             f'KL mean {kl.mean():.6f} p99 {np.quantile(kl,.99):.6f} top-1 {chunks[:,:,3].mean():.2%} '
                             f'overlap {chunks[:,:,4:].mean():.2%}')
            if kind == 'combined':
                summaries.append('Overlap by sparse layer: ' + ' '.join(f'{x:.2%}' for x in chunks[:,:,4:].mean(axis=(0,1))))
    assert len(metrics) == 12944 and len(exact) == 144
    with (dest / 'answers.jsonl').open('x') as f:
        for r in exact:
            print(json.dumps(r, ensure_ascii=False), file=f)
    with (dest / 'metrics.csv').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['depth','case','kind','row','nll_bf16','nll_fp8','kl','same_top1',*[f'overlap_{i}' for i in range(8)]])
        for row in metrics:
            writer.writerow([*row[:4], *[f'{x:.10g}' for x in row[4:]]])
    print(*summaries, sep='\n')
    with (dest / 'results.txt').open('x') as f:
        print(*summaries, sep='\n', file=f)
        for arm, (_, lines) in zip(arms, runs):
            print(f'\n{arm} SHA-256 of cases 0..60 in depth and case order: {digests[arm].hexdigest()}', file=f)
            print(*lines, sep='\n', file=f)
    for name in ['answers.jsonl','metrics.csv','results.txt']:
        print(name, hashlib.sha256((dest / name).read_bytes()).hexdigest())


if __name__ == '__main__':
    report(Path(sys.argv[1]), Path(sys.argv[2]))
