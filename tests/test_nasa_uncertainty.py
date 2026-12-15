import tempfile
import unittest
from pathlib import Path

import numpy as np

from nasa_uncertainty import checked_bytes, endpoint_groups, summarize


class UncertaintyTests(unittest.TestCase):
    def test_tails_and_boundaries(self):
        result = summarize([0, 1, 3, 4], [2, 2, 4, 2], [1] * 4, [3] * 4)
        self.assertEqual(result["coverage"], .5)
        self.assertEqual(result["below"], .25)
        self.assertEqual(result["above"], .25)
        self.assertEqual(result["outside"], 1)
        self.assertEqual(result["score"], 7)
        self.assertEqual(result["bias"], .5)

    def test_weighted_metrics(self):
        result = summarize([0, 2], [2, 2], [1, 1], [3, 3], [.25, .75])
        self.assertEqual(result["coverage"], .75)
        self.assertEqual(result["below"], .25)
        self.assertEqual(result["score"], 4.5)

    def test_invalid_arrays(self):
        for args in [([1], [1, 2], [0], [2]), ([np.nan], [1], [0], [2]),
                     ([1], [1], [2], [1]), ([1], [-1], [0], [2]),
                     ([1], [1], [0], [2], [0]), ([1], [1], [0], [2], [np.nan])]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                summarize(*args)

    def test_empty_groups(self):
        self.assertEqual(summarize([], [], [], []), {"n": 0})

    def test_group_boundaries(self):
        rows = np.zeros(6, dtype=[("age", int), ("model", float),
                                 ("wide_low", float), ("wide_high", float)])
        rows["age"] = [19, 20, 100, 101, 200, 201]
        result = endpoint_groups(rows, np.array([0, 30, 31, 100, 101, 150]))
        self.assertEqual([result[k]["n"] for k in
                          ("RUL 0-30", "RUL 31-100", "RUL >100")], [2, 2, 2])
        self.assertEqual([result[k]["n"] for k in
                          ("age <20", "age 20-100", "age 101-200", "age >200")], [1, 2, 2, 1])

    def test_archive_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.zip"
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                checked_bytes(path, "0" * 64)
