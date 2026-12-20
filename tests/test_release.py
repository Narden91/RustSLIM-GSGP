"""Reference values for the release's paired statistics."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from performance_tables import interval
from study_tables import signed_rank


class ReleaseStatistics(unittest.TestCase):
    def test_exact_signed_ranks(self):
        for differences, expected in [
            ([1, 2, 3], (0, 0.25)),
            ([-1, 1, 0], (1.5, 1)),
            ([0, 0], (0, 1)),
            ([-2, 1, 1], (3, 1)),
        ]:
            with self.subTest(differences=differences):
                self.assertEqual(signed_rank(differences), expected)

    def test_seed_bootstrap(self):
        for values, expected in [
            ([4, 2, 1], (2, 1, 4)),
            ([1, 1, 1], (1, 1, 1)),
        ]:
            with self.subTest(values=values):
                self.assertEqual(interval(values), expected)
