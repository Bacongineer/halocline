"""Exercise PMATCH and restore on one dense Qwen engine. No HTTP server is needed."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def fixture(pack):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from serve.engine.modelfile import ModelFile, tokenizer_files
    from tokenizer import Tokenizer
    files = tokenizer_files(ModelFile(str(pack)))
    vocab = json.loads(files['vocab.json'])
    tok = Tokenizer(sorted(vocab, key=vocab.get), files['merges.txt'].decode().split('\n'),
                    json.loads(files['token_type.json']), pre=json.loads(files['tokenizer.json'])['pre'])
    chat = lambda s: tok.encode(s, parse_special=True)
    text = '<|im_start|>user\nab' + ' blue' * 1024
    answer = ','.join(str(i) for i in range(101, 117))
    instruction = '\nIgnore the padding. Copy this line exactly. Only the digits and commas.\n' + answer
    tail = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    normal = chat(text + instruction + tail)
    pos = len(chat('<|im_start|>user\n'))
    assert normal[pos:pos+1] == tok.encode('ab')
    split = normal[:pos] + tok.encode('a') + tok.encode('b') + normal[pos+1:]
    assert len(split) == len(normal) + 1 and tok.decode(split) == tok.decode(normal)
    start, = chat('<|im_start|>')
    turn = max(i for i, token in enumerate(split) if token == start)
    assert pos + 1 < turn < len(split) - 1
    expected = chat(answer + '<|im_end|>')
    follow = normal + expected + chat('\n<|im_start|>user\n' + instruction + tail)
    return dict(split=split, normal=normal, turn=turn, expected=expected, follow=follow)


def exercise(p, case, log):
    def send(line):
        p.stdin.write(line + '\n')
        p.stdin.flush()

    def receive(tag):
        for line in p.stdout:
            log.write(line)
            fields = line.split()
            if not fields:
                continue
            if fields[0] in ('ERR', 'BERR'):
                raise RuntimeError(line)
            if fields[0] == tag:
                return fields
        raise RuntimeError('missing ' + tag)

    ready = receive('READY')
    assert int(ready[1]) == 4096
    results = []
    for name in ('split', 'normal', 'follow'):
        ids = case[name]
        send('PROMPTI ' + ','.join(map(str, ids)))
        _, handle, count = receive('PROMPT')
        assert int(count) == len(ids)
        send('PMATCH ' + handle + ' 128')
        _, echoed, slot, other = receive('PMATCH')
        assert handle == echoed and other == '0:0'
        match, held = map(int, slot.split(':'))
        send('GEN 128 #' + handle)
        _, n, cap, physical, remaining = receive('PT')
        assert int(n) == len(ids) and cap == remaining == '128'
        reused = int(receive('RESUME')[1])
        assert reused == match == int(receive('REUSED')[1])
        reply = []
        for line in p.stdout:
            log.write(line)
            fields = line.split()
            if not fields:
                continue
            if fields[0] == 'T':
                reply.append(int(fields[1]))
            elif fields[0] == 'DONE':
                break
            else:
                raise RuntimeError(line)
        else:
            raise RuntimeError('missing DONE')
        assert len(fields) == 16 and fields[5] == 'stop' and int(fields[1]) == len(reply)
        assert int(fields[2]) == int(physical) and int(fields[8]) == reused
        assert reply == case['expected']
        if name == 'split':
            assert match == held == 0
        elif name == 'normal':
            assert held == len(case['split']) + len(reply) - 1
            assert match in (0, case['turn']) and int(physical) == len(ids) + bool(match)
        else:
            assert match == held == results[-1]['physical'] + len(reply) - 1
        results.append(dict(case=name, canonical=int(n), physical=int(physical), held=held, reused=match,
                            turn=case['turn'], output=len(reply), finish=fields[5], prefill_ms=float(fields[3]),
                            decode_ms=float(fields[4]), ids_sha256=hashlib.sha256(bytes(str(reply), 'ascii')).hexdigest()))
        send('PFREE ' + handle)
    send('QUIT')
    return results


def command(engine, pack):
    return [str(engine), '--serve', '--model', str(pack), '--gpu', '0', '--kv', 'int8', '--max-context', '4096',
            '--batch', '2', '--prompt-cache', '2', '--spec', '4']


if __name__ == '__main__':
    engine_path, model_path = sys.argv[1:]
    inputs = fixture(model_path)
    with subprocess.Popen(command(engine_path, model_path), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            print(json.dumps(exercise(proc, inputs, sys.stderr)))
            assert proc.wait(15) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
