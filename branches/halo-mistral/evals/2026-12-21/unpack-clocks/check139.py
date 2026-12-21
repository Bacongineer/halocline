"""Run in the extracted clock record. Group event times by the two boundary snapshots."""
from pathlib import Path
from statistics import median, mean
import hashlib
import json
import math

order = ['A1', 'B1', 'B2', 'A2']
job = json.loads(Path('job.json').read_text())
assert job['parts'] == [order]
weights = {'ffn': 33423360, 'w1_group': 16711680, 'w2_group': 16711680}
all_samples = {label: {} for label in weights}
by_clock = {label: {} for label in weights}
for key in order:
    arm = Path(key)
    assert job['commands'][key]['exe'] == job['pair']['REF' if key.startswith('A') else 'NEW']
    assert (arm / 'exit').read_text() == '0\n'
    data = (arm / 'out.bin').read_bytes()
    assert len(data) == 166912 and hashlib.sha256(data).hexdigest() == 'd7b569bd1e6097c9d8d9bf3037a27722b3e2950764417fe3a5d1a30c23c475a8'
    lines = (arm / 'log').read_text().splitlines()
    assert len(lines) == len(weights) * 32
    for label, size in weights.items():
        samples = all_samples[label][key] = []
        for i in range(32):
            v = lines.pop(0).split()
            assert len(v) == 11 and v[:3] == [label, str(i), str(size)]
            us, rate = map(float, v[3:5])
            assert math.isfinite(us) and us > 0 and abs(size / us / 1000 - rate) < 0.001
            samples.append(us)
            sm, mem, reasons, sm2, mem2, reasons2 = map(int, v[5:])
            if (sm, mem) == (sm2, mem2) and not (reasons | reasons2) & 0xcc:
                by_clock[label].setdefault((sm, mem), {}).setdefault(key, []).append(us)
print('450 W. All four outputs match the frozen capture. A1 B1 B2 A2. Logical weight GB/s, not DRAM traffic.')
for label, groups in all_samples.items():
    def report(name, series):
        times = [median(series[k]) for k in order]
        a, b = mean(times[::3]), mean(times[1:3])
        print(label, name, 'n', *[len(series[k]) for k in order], 'us', *[round(t, 3) for t in times],
              'GB/s', *[round(weights[label] / t / 1000, 2) for t in times], 'delta %', round(100 * (b / a - 1), 2),
              'both faster', max(times[1:3]) < min(times[::3]))
    report('all', groups)
    for clocks, series in sorted(by_clock[label].items()):
        if set(series) == set(order) and min(map(len, series.values())) >= 3:
            report(clocks, series)
        else:
            print(label, clocks, 'insufficient samples', *[len(series.get(k, [])) for k in order])
