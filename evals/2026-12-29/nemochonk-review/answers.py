#!/usr/bin/env python3
"""Offline quality and concurrent fixture for PR #235."""

import json
import subprocess
import sys
import time
from pathlib import Path

PREFIX = '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]'
TAIL = '[/INST][THINK][/THINK]'
STOP = 2
MAX_OUTPUT = 64
SLOTS = 6
CATEGORIES = {'arithmetic', 'reasoning', 'factual', 'code', 'extraction', 'structured'}

# This key is hand-authored. Do not replace its answers with model output.
KEY = [
    ('arith-01', 'arithmetic', 'What is 17 + 25?', '42'),
    ('arith-02', 'arithmetic', 'What is 9 * 6?', '54'),
    ('arith-03', 'arithmetic', 'What is (144 / 12) * 9 - 7?', '101'),
    ('arith-04', 'arithmetic', 'An item costs 240 dollars before a 15% discount. What is the discounted price in whole dollars?', '204'),
    ('reason-01', 'reasoning', 'All cats are mammals. All mammals are animals. Ada is a cat. Is Ada an animal? Answer yes or no.', 'yes'),
    ('reason-02', 'reasoning', 'The sequence doubles each step: 2, 4, 8, 16. What is the second number after 16?', '64'),
    ('reason-03', 'reasoning', 'A box holds 4 red and 6 blue marbles. Can one random draw guarantee a red marble? Answer yes or no.', 'no'),
    ('reason-04', 'reasoning', 'Three workers finish a job in 6 hours. How many hours do 6 workers need at the same individual rate?', '3'),
    ('fact-01', 'factual', 'What is the capital of France?', 'Paris'),
    ('fact-02', 'factual', 'What is the chemical formula for water?', 'H2O'),
    ('fact-03', 'factual', 'Which planet is known as the Red Planet?', 'Mars'),
    ('fact-04', 'factual', 'What is the largest prime number less than 10?', '7'),
    ('code-01', 'code', 'Code:\ndef f(x):\n    return x * 3 + 1\nWhat does f(5) return?', '16'),
    ('code-02', 'code', 'Code:\nvalues = [2, 4, 6]\nprint(values[-1])\nWhat is printed?', '6'),
    ('code-03', 'code', 'Python:\ndef f(n):\n    return sum(i for i in range(1, n) if i % 3 == 1)\nWhat is f(10)?', '12'),
    ('code-04', 'code', 'Code:\ndef f(s):\n    return s[::-1]\nWhat is f("abc")?', 'cba'),
    ('extract-01', 'extraction', 'From "id=abc-123; name=blue; count=7", what is the value of count?', '7'),
    ('extract-02', 'extraction', 'From "alpha, beta, gamma, delta", what is the third item?', 'gamma'),
    ('extract-03', 'extraction', 'In "2026-12-27", what is the two-digit month number?', '12'),
    ('extract-04', 'extraction', 'From "key=value; enabled=false; retries=3", what is the value of retries?', '3'),
    ('struct-01', 'structured', 'JSON {"a": 3, "b": 8}: what is a + b?', '11'),
    ('struct-02', 'structured', 'JSON {"items": ["red", "green", "blue"]}: what is the second item?', 'green'),
    ('struct-03', 'structured', 'CSV "name,age\nAda,36\nBen,40": which name has age 40?', 'Ben'),
    ('struct-04', 'structured', 'JSON {"user": {"id": 42, "active": true}}: what is the user id?', '42'),
]


def arguments(pack, profile, mode):
    if mode not in ('ref', 'solo', 'batch'):
        raise ValueError('mode must be ref, solo or batch')
    kv = 'bf16' if mode == 'ref' else 'fp8'
    return [
        '--serve', '--model', str(pack), '--gpu', '0', '--batch', str(SLOTS),
        '--prompt-cache', '0', '--trunk', 'bf16', '--vision-weights', 'on-demand',
        '--resident-experts', '--kv', kv, '--prefill', '2048',
        '--max-context', '8192', '--spec', '0', '--suffix-draft', '0',
        '--expert-profile', str(profile), '--expert-cache', '5400', '--adapt-swaps', '0',
    ]


def load_tokenizer(pack):
    # The caller runs from the repository root for production tokenizer imports.
    sys.path.insert(0, str(Path.cwd()))
    from serve.engine.modelfile import ModelFile, tokenizer_files
    from tokenizer import TekkenTokenizer
    return TekkenTokenizer.from_pack(tokenizer_files(ModelFile(str(pack))))


def make_fixtures(tok):
    if len(KEY) != 24 or len({row[0] for row in KEY}) != 24:
        raise ValueError('answer key must contain 24 unique IDs')
    if {row[1] for row in KEY} != CATEGORIES:
        raise ValueError('answer key categories are incomplete')
    fixtures = []
    for number, (ident, category, question, answer) in enumerate(KEY):
        padding = ''.join(
            f'Record {i}: filler {(i * 37 + 11 * number) % 1009} units.\n' for i in range(48)
        )
        if not answer or any(char.isspace() for char in answer):
            raise ValueError(f'{ident}: answer must be one short value')
        body = ('\n' + padding +
                'Ignore the records. Reply with the value alone. Use digits for numbers. '
                'Do not include units, quotes or explanations.\n' + question + '\n')
        ids = (tok.encode(PREFIX, parse_special=True) + tok.encode(body) +
               tok.encode(TAIL, parse_special=True))
        expected = tok.encode(answer) + [STOP]
        if len(ids) <= 64:
            raise ValueError(f'{ident}: prompt has only {len(ids)} tokens')
        if len(expected) > MAX_OUTPUT:
            raise ValueError(f'{ident}: expected output exceeds {MAX_OUTPUT} tokens')
        if tok.decode(expected[:-1]) != answer:
            raise ValueError(f'{ident}: answer does not round-trip through tokenizer')
        fixtures.append({
            'id': ident, 'category': category, 'question': question, 'answer': answer,
            'ids': ids, 'expected': expected,
        })
    return fixtures


def check(pack):
    tok = load_tokenizer(pack)
    fixtures = make_fixtures(tok)
    print(json.dumps({
        'pack': str(pack),
        'questions': len(fixtures),
        'categories': sorted(CATEGORIES),
        'min_prompt_tokens': min(len(item['ids']) for item in fixtures),
        'max_prompt_tokens': max(len(item['ids']) for item in fixtures),
        'max_expected_tokens': max(len(item['expected']) for item in fixtures),
    }, sort_keys=True))


class Engine:
    SKIP = {'INFO', 'CONV', 'PP', 'PL', 'PT', 'REUSED', 'RESUME',
            'PROGRESS', 'VIDEO', 'PFREE'}

    def __init__(self, proc, trace):
        self.proc = proc
        self.trace = trace

    def send(self, line):
        self.trace.write(f'{time.monotonic_ns()} SEND {line}\n')
        self.trace.flush()
        self.proc.stdin.write(line + '\n')
        self.proc.stdin.flush()

    def next(self):
        while True:
            raw = self.proc.stdout.readline()
            if not raw:
                raise EOFError('engine closed stdout')
            self.trace.write(f'{time.monotonic_ns()} RECV {raw}')
            if not raw.endswith('\n'):
                self.trace.write('\n')
            self.trace.flush()
            if raw.startswith('auto flags: '):
                continue
            fields = raw.split()
            if not fields or fields[0] in self.SKIP:
                continue
            return fields


def wait_ready(engine):
    fields = engine.next()
    if fields[0] != 'READY' or fields[-1] != 'stop':
        raise RuntimeError(f'unexpected ready response: {fields}')


def prompt(engine, item):
    engine.send('PROMPTI ' + ','.join(map(str, item['ids'])))
    fields = engine.next()
    if (len(fields) != 3 or fields[0] != 'PROMPT' or
            int(fields[2]) != len(item['ids'])):
        raise RuntimeError(f'unexpected prompt response: {fields}')
    return fields[1]


def make_result(tok, item, tokens, finish):
    expected = item['expected']
    if finish not in ('stop', 'length') or not tokens or len(tokens) > MAX_OUTPUT:
        raise ValueError(f'{item["id"]}: invalid completion {finish} or length {len(tokens)}')
    stopped = finish == 'stop' and tokens[-1] == STOP
    output = tok.decode(tokens[:-1] if tokens[-1] == STOP else tokens)
    return {
        'id': item['id'], 'category': item['category'], 'answer': item['answer'],
        'expected_ids': expected, 'output_ids': tokens,
        'output': output, 'length': len(tokens), 'expected_length': len(expected),
        'exact': stopped and tokens == expected,
        'score': int(stopped and output.strip().casefold() == item['answer'].casefold()),
        'finish': finish,
    }


def run_solo(engine, tok, items):
    results = []
    for item in items:
        handle = prompt(engine, item)
        engine.send(f'GEN {MAX_OUTPUT} #{handle}')
        tokens = []
        finish = None
        done = False
        while not done:
            fields = engine.next()
            tag = fields[0]
            if tag == 'T':
                if len(fields) != 2:
                    raise RuntimeError(f'unexpected token response: {fields}')
                tokens.append(int(fields[1]))
            elif tag == 'DONE':
                if (len(fields) != 16 or int(fields[1]) != len(tokens) or int(fields[2]) != len(item['ids'])
                        or fields[6:8] != ['0', '0']):
                    raise RuntimeError(f'count or draft mismatch: {fields}')
                finish = fields[5]
                done = True
            else:
                raise RuntimeError(f'unexpected generation response: {fields}')
        engine.send(f'PFREE {handle}')
        results.append(make_result(tok, item, tokens, finish))
    return results


def run_batch(engine, tok, items):
    results = []
    for base in range(0, len(items), SLOTS):
        group = items[base:base + SLOTS]
        handles = [prompt(engine, item) for item in group]
        engine.send('\n'.join(f'BGEN {i} {MAX_OUTPUT} #{h}' for i, h in enumerate(handles)))
        admitted = set()
        positions = [0] * len(group)
        tokens = [[] for _ in group]
        finishes = [None] * len(group)
        done = set()
        while len(done) < len(group):
            fields = engine.next()
            tag = fields[0]
            if tag == 'BADM':
                if len(fields) < 2:
                    raise RuntimeError(f'unexpected admission response: {fields}')
                i = int(fields[1])
                if (not 0 <= i < len(group) or i in admitted
                        or fields[2:] != ['2', str(len(group[i]['ids'])), '0']):
                    raise RuntimeError(f'invalid admission row: {fields}')
                admitted.add(i)
                continue
            if tag not in ('BR', 'BT', 'BDONE'):
                raise RuntimeError(f'unexpected batch response: {fields}')
            i = int(fields[1])
            if i not in admitted or i in done:
                raise RuntimeError(f'invalid batch row: {fields}')
            size = len(group[i]['ids'])
            if tag == 'BR':
                if len(fields) < 3 or not positions[i] < int(fields[2]) < size or tokens[i]:
                    raise RuntimeError(f'invalid progress response: {fields}')
                positions[i] = int(fields[2])
                continue
            if tag == 'BT':
                if len(fields) < 3 or positions[i] != size - 1:
                    raise RuntimeError(f'invalid burst response: {fields}')
                tokens[i].extend(map(int, fields[2:]))
                continue
            if len(fields) != 7 or int(fields[2]) != len(tokens[i]) or fields[5:] != ['0', '0']:
                raise RuntimeError(f'output count mismatch: {fields}')
            finishes[i] = fields[3]
            done.add(i)
        for handle in handles:
            engine.send(f'PFREE {handle}')
        for i, item in enumerate(group):
            results.append(make_result(tok, item, tokens[i], finishes[i]))
    return results


def run(engine_path, pack, profile, out_name, mode):
    options = arguments(pack, profile, mode)
    tok = load_tokenizer(pack)
    items = make_fixtures(tok)
    out = Path(out_name)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'fixtures.json').open('x') as stream:
        json.dump(items, stream, indent=2)
        stream.write('\n')
    command = [str(engine_path)] + options
    with (out / 'trace.log').open('x') as trace:
        trace.write('COMMAND ' + json.dumps(command) + '\n')
        trace.flush()
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            client = Engine(proc, trace)
            wait_ready(client)
            if mode == 'batch':
                results = run_batch(client, tok, items)
            else:
                results = run_solo(client, tok, items)
            if len(results) != len(items):
                raise RuntimeError(f'expected {len(items)} results, got {len(results)}')
            client.send('QUIT')
            status = proc.wait(timeout=15)
            if status != 0:
                raise RuntimeError(f'engine exited with status {status}')
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            raise
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
            if proc.stdout is not None:
                proc.stdout.close()
    payload = {
        'mode': mode,
        'count': len(results),
        'scores': [result['score'] for result in results],
        'lengths': [result['length'] for result in results],
        'misses': [result['id'] for result in results if not result['score']],
        'results': results,
    }
    with (out / 'results.json').open('x') as stream:
        json.dump(payload, stream, indent=2)
        stream.write('\n')


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    try:
        if len(args) == 2 and args[0] == 'check':
            check(args[1])
            return 0
        if len(args) == 6 and args[0] == 'run':
            run(args[1], args[2], args[3], args[4], args[5])
            return 0
    except Exception as exc:
        print(f'answers.py: {exc}', file=sys.stderr)
        return 1
    print('usage: answers.py check PACK | answers.py run ENGINE PACK PROFILE OUT MODE', file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
