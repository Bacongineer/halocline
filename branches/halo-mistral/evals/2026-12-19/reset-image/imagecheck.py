"""Compare a text reply after an image turn with the same reply from a fresh engine."""
from pathlib import Path
import hashlib
import math
import struct
import subprocess
import sys


def check(directory):
    placement = []
    replies = []
    for label, prompts in [('fresh', [35]), ('switch', [71, 35])]:
        log = (directory / (label + '.err')).read_text().splitlines()
        slots, = [line for line in log if 'slots per layer' in line]
        placement.append(slots)
        lines = (directory / (label + '.out')).read_bytes().splitlines(keepends=True)
        if not any(b'media_max_tokens=3080' in line and b'drafter=mtp' in line and b'kv=bf16' in line for line in lines):
            raise ValueError('vision, MTP or BF16 missing')
        enc = [line.split()[0:5] for line in lines if line.startswith(b'ENC ')]
        if enc != ([] if label == 'fresh' else [[b'ENC', b'OK', b'36', b'6', b'6']]):
            raise ValueError('unexpected image grid')
        tokens = []
        ends = []
        for line in lines:
            if line.startswith(b'ERR'):
                raise ValueError(line)
            if line.startswith(b'T '):
                tokens.append(line)
            if line.startswith(b'DONE '):
                row = line.split()
                if not (len(tokens) == int(row[1]) > 0 and row[8] == b'0' and row[14] == row[2]):
                    raise ValueError(line)
                if int(row[2]) == 71:
                    ids = [int(t.split()[1]) for t in tokens]
                    if row[5] != b'stop' or ids[-3:] not in ([35, 12799, 2], [35, 8720, 2]):
                        raise ValueError('expected Red from the image')
                else:
                    if len(tokens) != 48 or row[5] != b'length' or int(row[7]) <= 0:
                        raise ValueError('incomplete text or no drafts')
                    replies.append(b''.join(tokens))
                ends.append(int(row[2]))
                tokens = []
        if ends != prompts or tokens:
            raise ValueError('wrong prompt sequence')
    raw = (directory / 'red.sve').read_bytes()
    if struct.unpack_from('<5i', raw) != (0x31455653, 36, 6, 6, 3072) or len(raw) != 20 + 36 * 3072 * 4:
        raise ValueError('bad image header')
    values = struct.unpack_from('<110592f', raw, 20)
    if not all(map(math.isfinite, values)) or not any(values):
        raise ValueError('bad image embeddings')
    if placement[0] != placement[1] or len(replies) != 2 or replies[0] != replies[1]:
        raise ValueError('expert capacity or text differs')
    print(placement[0], hashlib.sha256(replies[0]).hexdigest())


def run(engine, pack, directory, before=None):
    directory.mkdir()
    picture = 'branches/halo-mistral/examples/vision/red_square.png'
    vector = directory / 'red.sve'
    # Mistral5Template and Tekken: What is the main color of this image? Answer with one word.
    grid = ([10] * 6 + [12]) * 5 + [10] * 6 + [13]
    image = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3] + grid
    image.extend([14603, 1460, 1327, 4271, 4768, 1398, 1769, 6040, 1063, 7639, 1724, 2906, 2828, 1046, 4])
    text = ','.join(Path('data/bench/conv.ids').read_text().strip().split(',')[3:])
    cmd = [engine, '--model', pack, '--serve', '--vision', '--image-pad-id', '10', '--max-context', '8192',
           '--expert-cache', '500', '--spec', '4']
    for label in ['fresh', 'switch']:
        if before:
            before()
        requests = [f'GEN 48 temperature=0 seed=43 {text}', 'QUIT']
        if label == 'switch':
            requests[:0] = [f'ENC {picture} {vector}',
                            f'GENI 64 temperature=0 seed=43 {vector} ' + ','.join(map(str, image))]
        with (directory / (label + '.err')).open('x') as err, (directory / (label + '.out')).open('x') as out:
            with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True) as proc:
                try:
                    for line in proc.stdout:
                        out.write(line)
                        out.flush()
                        if line.startswith(('ERR', 'ENC ERR')):
                            raise ValueError(line)
                        if line.startswith(('READY ', 'ENC OK ', 'DONE ')):
                            request = requests.pop(0)
                            proc.stdin.write(request + '\n')
                            proc.stdin.flush()
                            if request == 'QUIT':
                                break
                    if proc.wait(timeout=20) or requests:
                        raise RuntimeError(label)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
    check(directory)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
