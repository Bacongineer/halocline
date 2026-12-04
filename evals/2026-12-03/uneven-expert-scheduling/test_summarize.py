"""Check the public table calculation and its refusal cases."""
import copy
import csv
from pathlib import Path
import unittest

from summarize import analyze


class ServingSummaryTests(unittest.TestCase):
    def setUp(self):
        with Path(__file__).with_name('serving-pairs.csv').open(newline='') as stream:
            self.rows = list(csv.DictReader(stream))

    def test_retained_rates(self):
        result = analyze(self.rows)
        self.assertAlmostEqual(result['typical']['control_tokens_per_second'], 171.9974249036341)
        self.assertAlmostEqual(result['typical']['finer_tokens_per_second'], 179.16995029755842)
        self.assertAlmostEqual(result['near-limit']['control_tokens_per_second'], 122.87013380709729)
        self.assertAlmostEqual(result['near-limit']['finer_tokens_per_second'], 124.12685042552765)

    def test_missing_pair(self):
        with self.assertRaises(ValueError):
            analyze(self.rows[:-1])

    def test_duplicate_pair(self):
        with self.assertRaises(ValueError):
            analyze(self.rows + [self.rows[0]])

    def test_invalid_fields(self):
        for key, value in (
            ('finish0', 'length'), ('pair_seconds', 'nan'), ('direct_reclaim_pages', '1'),
            ('cache_slots', '1'), ('reused0', '0'),
        ):
            with self.subTest(field=key):
                changed = copy.deepcopy(self.rows)
                changed[0][key] = value
                with self.assertRaises(ValueError):
                    analyze(changed)


if __name__ == '__main__':
    unittest.main()
