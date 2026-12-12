"""Regression coverage for NYC 311's shared streaming checksum integration."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ml_common.integrity import sha256_file
from train_nyc311_baseline import read_data


class NYC311SharedChecksumTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.data_path = self.folder / "closed_requests.csv"
        columns = [
            "created_date", "complaint_type", "borough", "channel",
            "hour", "weekday", "month", "over_72h",
        ]
        with self.data_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for year, label in ((2024, 0), (2025, 1), (2026, 0)):
                from datetime import datetime
                dt = datetime(year, 9, 1, 9, 0)
                writer.writerow({
                    "created_date": dt.isoformat(),
                    "complaint_type": "Noise",
                    "borough": "QUEENS",
                    "channel": "ONLINE",
                    "hour": dt.hour,
                    "weekday": dt.weekday(),
                    "month": dt.month,
                    "over_72h": label,
                })
        self.summary_path = self.folder / "summary.json"
        self.summary_path.write_text(json.dumps({
            "csv_sha256": hashlib.sha256(self.data_path.read_bytes()).hexdigest(),
            "model_rows": 3,
            "positive_rows": 1,
        }), encoding="utf-8")

    def test_shared_digest_matches_nyc_data_manifest(self):
        source_rows, labels, years, fingerprint = read_data(self.folder)
        self.assertEqual(fingerprint, sha256_file(self.data_path))
        self.assertEqual(len(source_rows), 3)
        self.assertEqual(labels.tolist(), [0, 1, 0])
        self.assertEqual(years.tolist(), [2024, 2025, 2026])

    def test_changed_data_fails_original_checksum_guard(self):
        self.data_path.write_bytes(self.data_path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "CSV checksum differs"):
            read_data(self.folder)


if __name__ == "__main__":
    unittest.main()
