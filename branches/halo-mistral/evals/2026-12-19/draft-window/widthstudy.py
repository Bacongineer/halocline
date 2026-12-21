"""Run one pair of ABBA series. Use a new results directory for each series."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


PROMPTS = {
    'prose': '2599,47755,14493,3828,8846,6798,3575,1327,5950,66540,26049,1327,16939,1046,1879,6259,30612,1044',
    'json': '1091,3745,1328,1557,1049,2690,3425,1557,1055,5150,1328,1557,1050,2690,3425,1557,1963,5150,1328,1557,1051,2690,3425,1557,2466,5150,1328,1557,1052,1044',
    'repeat': '3169,18677,16080,6309,18677,16080,6309,18677,16080,6309,18677,16080,6309,18677,16080,6309',
}
ORDERS = {'low': [-1, 0, 1, 1, 0, 0, 2, 2, 0], 'high': [0, 3, 3, 0, 0, 4, 4, 0]}


def measure(engine, pack, target, width):
    cmd = [engine, '--model', pack, '--serve', '--max-context', '8192', '--expert-cache', '500',
           '--spec', '0' if width < 0 else '4']
    if width >= 0:
        cmd += ['--draft-log', target.with_suffix('.log')]
    if width > 0:
        cmd += ['--draft-window', str(width)]
    print(target, width, os.getloadavg(), flush=True)
    with target.with_suffix('.out').open('x') as out, target.with_suffix('.err').open('x') as err:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=err, text=True) as proc:
            todo = list(PROMPTS.values())
            try:
                for line in proc.stdout:
                    out.write(line)
                    if line.startswith('ERR'):
                        raise ValueError(line)
                    if line.startswith(('READY ', 'DONE ')):
                        request = 'GEN 48 temperature=0 seed=43 ' + todo.pop(0) if todo else 'QUIT'
                        proc.stdin.write(request + '\n')
                        proc.stdin.flush()
                        if request == 'QUIT':
                            break
                if proc.wait(timeout=20) or todo:
                    raise RuntimeError(target)
            finally:
                if proc.poll() is None:
                    proc.terminate()


def read(target, width):
    err = target.with_suffix('.err').read_text()
    slots, = re.findall(r'expert cache: (\d+) slots per layer', err)
    lines = target.with_suffix('.out').read_text().splitlines()
    if not any('kv=bf16' in line and (width < 0 or 'drafter=mtp' in line) for line in lines):
        raise ValueError('wrong KV or missing drafter')
    replies, tokens, groups = [], [], []
    if width >= 0:
        for line in target.with_suffix('.log').read_text().splitlines():
            if line == 'R temp=0 S=4':
                groups.append([])
            elif line.startswith('W '):
                groups[-1].append(line.split()[1:])
            else:
                raise ValueError(line)
        if len(groups) != len(PROMPTS):
            raise ValueError('wrong number of request logs')
    for line in lines:
        if line.startswith('T '):
            tokens.append(int(line.split()[1]))
        if not line.startswith('DONE '):
            continue
        name = list(PROMPTS)[len(replies)]
        row = line.split()
        if not (len(tokens) == int(row[1]) > 0 and int(row[2]) == int(row[14]) == len(PROMPTS[name].split(','))
                and row[5] in ('stop', 'length') and row[8] == '0' and (row[5] == 'stop' or len(tokens) == 48)):
            raise ValueError(line)
        windows = groups[len(replies)] if groups else []
        offered = accepted = 0
        for i, w in enumerate(windows):
            t, a, lookup = map(int, w[:3])
            asked, drawn = map(int, w[7:9])
            dec, draft = map(float, w[9:11])
            if not (0 <= a < t <= 4 and 0 <= drawn <= asked <= 3 and lookup in (0, 1)):
                raise ValueError(w)
            if lookup and (width or not i or t < 2 or len(w) != 11):
                raise ValueError(w)
            if not lookup and (t > drawn + 1 or len(w) != 11 + drawn):
                raise ValueError(w)
            if not all(math.isfinite(v) and v >= 0 for v in (dec, draft)):
                raise ValueError('invalid restore time')
            if i and width > 0 and (asked != width - 1 or t > width):
                raise ValueError('wrong forced width')
            if i + 1 < len(windows) and (dec or (draft > 0) != (a < t - 1)):
                raise ValueError('wrong restore attribution')
            accepted += a
            offered += t - 1
        if (accepted, offered) != tuple(map(int, row[6:8])) or (width >= 0 and not windows):
            raise ValueError('draft counts differ')
        replies.append(dict(name=name, width=width, slots=int(slots), tokens=tokens, finish=row[5], prefill=float(row[3]),
                            decode=float(row[4]), accepted=accepted, offered=offered, widths=[int(w[0]) for w in windows],
                            decode_restore=sum(float(w[9]) for w in windows), draft_restore=sum(float(w[10]) for w in windows)))
        tokens = []
    if len(replies) != len(PROMPTS) or tokens:
        raise ValueError('incomplete replies')
    return replies


def series(engine, pack, directory, order, before=None):
    directory.mkdir()
    for i, width in enumerate(ORDERS[order]):
        if before:
            before()
        target = directory / str(i)
        measure(engine, pack, target, width)
        time.sleep(2)
    results = [read(directory / str(i), w) for i, w in enumerate(ORDERS[order])]
    with (directory / 'summary.json').open('x') as f:
        json.dump(results, f, indent=2)
    for group in zip(*results):
        active = [r for r in group if r['width'] >= 0]
        if any((r['slots'], r['tokens'], r['finish']) != (active[0]['slots'], active[0]['tokens'], active[0]['finish']) for r in active):
            raise ValueError('placement or greedy output differs: ' + group[0]['name'])


if __name__ == '__main__':
    series(sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4])
