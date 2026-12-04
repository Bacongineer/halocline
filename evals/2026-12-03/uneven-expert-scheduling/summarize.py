"""Recompute the retained serving comparison from per-pair counters."""
import csv
import itertools
import json
import math
from pathlib import Path
import statistics
import sys

ARMS = ('control-a', 'finer-a', 'finer-b', 'control-b')
DEPTHS = ('typical', 'near-limit')


def analyze(rows):
    expected = set(itertools.product(ARMS, DEPTHS, (1, 2)))
    seen = set()
    rates = {depth: {arm: [] for arm in ARMS} for depth in DEPTHS}
    prefixes = {depth: set() for depth in DEPTHS}
    capacities = {depth: set() for depth in DEPTHS}
    hashes = {'control': set(), 'finer': set()}
    for row in rows:
        key = row['arm'], row['depth'], int(row['repeat'])
        if key not in expected or key in seen:
            raise ValueError(f'Unexpected or duplicate pair: {key}')
        seen.add(key)
        arm, depth, _ = key
        seconds = float(row['pair_seconds'])
        outputs = [int(row['output0']), int(row['output1'])]
        if not math.isfinite(seconds) or seconds <= 0 or min(outputs) <= 0:
            raise ValueError(f'Invalid timing or token count: {key}')
        for slot in (0, 1):
            if row[f'finish{slot}'] != 'stop' or row[f'content_check{slot}'] != 'true':
                raise ValueError(f'Failed recorded reply check: {key}, slot {slot}')
        if int(row['direct_reclaim_pages']) or int(row['memory_limit_events']):
            raise ValueError(f'Resource-confounded pair: {key}')
        prefixes[depth].add(tuple(int(row[field]) for field in ('prompt0', 'reused0', 'prompt1', 'reused1')))
        capacities[depth].add(int(row['cache_slots']))
        hashes[arm.split('-')[0]].add(row['executable_sha256'])
        rates[depth][arm].append(sum(outputs) / seconds)
    if seen != expected:
        raise ValueError(f'Missing pairs: {sorted(expected - seen)}')
    if any(len(values) != 1 for values in (*prefixes.values(), *capacities.values(), *hashes.values())):
        raise ValueError('Prefix counts, capacity, or executable identity changed within a comparison group')
    if hashes['control'] == hashes['finer']:
        raise ValueError('Control and candidate executable identities match')
    result = {}
    for depth in DEPTHS:
        control = statistics.mean(value for arm in ('control-a', 'control-b') for value in rates[depth][arm])
        finer = statistics.mean(value for arm in ('finer-a', 'finer-b') for value in rates[depth][arm])
        launches = {arm: statistics.mean(values) for arm, values in rates[depth].items()}
        result[depth] = {
            'control_tokens_per_second': control,
            'finer_tokens_per_second': finer,
            'change_percent': 100 * (finer / control - 1),
            'launch_means': launches,
            'both_finer_launches_above_both_controls': min(launches[arm] for arm in ('finer-a', 'finer-b')) >
                max(launches[arm] for arm in ('control-a', 'control-b')),
            'expert_cache_slots': next(iter(capacities[depth])),
        }
    return result


def main():
    if len(sys.argv) > 2:
        raise SystemExit('Usage: summarize.py [serving-pairs.csv]')
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).with_name('serving-pairs.csv')
    with path.open(newline='') as stream:
        result = analyze(list(csv.DictReader(stream)))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
