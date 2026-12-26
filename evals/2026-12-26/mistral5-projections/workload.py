"""Use the same slot sequence as the worker comparison with one extra greedy request."""
from pathlib import Path
import runpy

suite = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'mistral5-workers' / 'workload.py'))
run = suite['run']
solo = suite['solo']
lengths = suite['lengths']
prose = ('Explain to a software engineer why reading a file twice can be faster the second time. '
         'In about 150 words, distinguish the operating system page cache from the CPU cache and give a concrete example.')
solo.insert(2, ('prose', 0, prose, 56, 768))
