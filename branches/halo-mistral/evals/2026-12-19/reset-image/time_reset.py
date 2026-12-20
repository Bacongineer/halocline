"""Build and run a reset timing fixture from the current Release build. Run from the source root."""
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


def build(directory):
    root = Path.cwd()
    b = root / 'build'
    src = root / 'src/models/mistral5/model.cpp'
    cache = (b / 'CMakeCache.txt').read_text().splitlines()
    assert (b / 'build.ninja').exists() and 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in cache
    assert 'CMAKE_BUILD_TYPE:STRING=Release' in cache
    commands = subprocess.check_output(['ninja', '-t', 'commands', 'bin/halocline'], cwd=b, text=True).splitlines()
    cc, = [shlex.split(line) for line in commands if line.endswith(' ' + str(src))]
    link = shlex.split(commands[-1])
    print('link', link[link.index('-o') + 1], flush=True)
    assert link[link.index('-o') + 1] == 'bin/halocline' and link[:2] == [':', '&&'] and link[-2:] == ['&&', ':']
    link = [s for s in link[2:-2] if not s.startswith('-Wl,--dependency-file=')]
    cc = cc[:cc.index('-MD')]
    obj = str(directory / 'timed.o')
    exe = directory / 'timed-reset'
    link[link.index('-o') + 1] = str(exe)
    link.insert(link.index('libmodel_mistral5.a'), obj)
    print('fixture', link[link.index('-o') + 1], flush=True)
    assert exe.is_absolute() and not directory.exists()
    source = src.read_text()
    begin = '    bool reset_state() {\n'
    end = '        reset_incomplete_ = false;\n        return true;'
    assert source.count(begin) == source.count(end) == 1 and 'reset_begin_time' not in source
    source = source.replace(begin, begin + '        const auto reset_begin_time = std::chrono::steady_clock::now();\n')
    source = source.replace(end, '''        reset_incomplete_ = false;
        const auto elapsed = std::chrono::steady_clock::now() - reset_begin_time;
        std::fprintf(stderr, "RESET_ROWS_US %lld %lld %.3f\\n", (long long) target_rows, (long long) drafter_rows,
                     std::chrono::duration<double, std::micro>(elapsed).count());
        return true;''')
    directory.mkdir()
    fixture = directory / 'timed.cpp'
    fixture.write_text(source)
    subprocess.run(cc + ['-Werror', '-I' + str(src.parent), '-o', obj, '-c', fixture], cwd=b, check=True)
    subprocess.run(link, cwd=b, check=True)
    assert exe.read_bytes().count(b'RESET_ROWS_US') == 1
    print(exe, hashlib.sha256(exe.read_bytes()).hexdigest())


def requests():
    a, b, c = [(Path('data/bench') / (name + '.ids')).read_text().strip().split(',')[skip:]
               for name, skip in [('struct', 0), ('conv', 3), ('prose', 4)]]
    return [a, b, c, b, a, b]


def check(directory, label, cap):
    prompt = requests()
    log = (directory / (label + '.err')).read_text().splitlines()
    slots, = [s for s in log if 'slots per layer' in s]
    spans = [s.split()[1:] for s in log if s.startswith('RESET_ROWS_US ')]
    assert len(spans) == len(prompt) and spans[0][:2] == ['0', '0']
    lines = (directory / (label + '.out')).read_bytes().splitlines(keepends=True)
    assert f'READY {cap} stop\n'.encode() in lines
    assert any(b'drafter=mtp' in s and b'kv=bf16' in s for s in lines)
    index = 0
    tokens = []
    hashes = []
    for line in lines:
        if line.startswith(b'T '):
            tokens.append(line)
        if line.startswith(b'DONE '):
            row = line.split()
            assert len(tokens) == int(row[1]) == 16 and row[5] == b'length' and row[8] == b'0'
            assert len(prompt[index]) == int(row[2]) == int(row[14]) and int(row[7]) > 0
            t, d, us = spans[index]
            assert 0 < float(us) < float('inf')
            if index:
                previous = len(prompt[index - 1])
                if not (previous <= int(t) <= cap and previous - 1 <= int(d) <= cap):
                    raise ValueError(f'{label}: insufficient prompt coverage or capacity exceeded: {t}, {d}')
            hashes.append(hashlib.sha256(b''.join(tokens)).hexdigest())
            index += 1
            tokens.clear()
    # records.txt, arm 0. Equal arms alone cannot detect a common output regression.
    a = '523d7f6c46d2fee1a8e5f241008e49493b5177b47741763d56634f4f05a5fe2c'
    b = 'bb1cab84ec6b4e0b4ef6519ecfc6c4c0bee59ab3e9c25ca8eca8832a59190375'
    c = 'afe8a988efc24b1007b31f0e32f1d424bb3fc83a619f58b96e61d5921557566a'
    if tokens or hashes != [a, b, c, b, a, b]:
        raise ValueError(f'{label}: timed replies differ from records.txt')
    return slots, hashes, spans


def run(engine, pack, directory, guard=None):
    directory.mkdir()
    reference = None
    for j, cap in enumerate([8192, 32768, 32768, 8192]):
        if guard:
            guard()
        label = str(j)
        cmd = [engine, '--model', pack, '--serve', '--max-context', str(cap), '--expert-cache', '500', '--spec', '4']
        print(label, cap, os.getloadavg(), flush=True)
        with (directory / (label + '.err')).open('x') as err, (directory / (label + '.out')).open('x') as out:
            pending = requests()
            times = []
            with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True) as proc:
                try:
                    for line in proc.stdout:
                        if line.startswith('DONE '):
                            times.append((time.monotonic_ns() - start) / 1e6)
                        out.write(line)
                        if line.startswith('ERR'):
                            raise ValueError(line)
                        if line.startswith(('READY ', 'DONE ')):
                            msg = 'GEN 16 temperature=0 seed=43 ' + ','.join(pending.pop(0)) if pending else 'QUIT'
                            start = time.monotonic_ns()
                            proc.stdin.write(msg + '\n')
                            proc.stdin.flush()
                            if msg == 'QUIT':
                                break
                    assert proc.wait(timeout=20) == 0 and not pending and len(times) == len(requests())
                finally:
                    if proc.poll() is None:
                        proc.terminate()
        slots, hashes, spans = check(directory, label, cap)
        if reference is None:
            reference = hashes
        assert hashes == reference
        print(slots, hashes, spans, times, flush=True)
        (directory / (label + '.ms')).write_text(''.join(f'{x:.6f}\n' for x in times))
        time.sleep(3)


if __name__ == '__main__':
    target = Path(sys.argv[2]).resolve()
    if sys.argv[1] == 'build':
        build(target)
    elif sys.argv[1] == 'run':
        run(target / 'timed-reset', sys.argv[3], Path(sys.argv[4]))
    else:
        sys.exit('expected build or run')
