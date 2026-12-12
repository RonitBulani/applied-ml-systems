import hashlib
import tempfile
import unittest
from pathlib import Path

from ml_common.integrity import sha256_file
from train_olist_mlflow_v2 import sha256_file as olist_sha256_file


class SharedIntegrityTests(unittest.TestCase):
    def test_matches_hashlib(self):
        data = bytes(range(256)) * 11
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.dat"
            path.write_bytes(data)
            expected = hashlib.sha256(data).hexdigest()
            self.assertEqual(sha256_file(path), expected)
            self.assertEqual(sha256_file(path, chunk_size=7), expected)
            self.assertEqual(olist_sha256_file(path), expected)

    def test_empty_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty"
            path.write_bytes(b"")
            self.assertEqual(sha256_file(path), hashlib.sha256(b"").hexdigest())

    def test_invalid_chunk_size(self):
        for invalid in (0, -1, True, 1.5):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                sha256_file("unused", chunk_size=invalid)


if __name__ == "__main__":
    unittest.main()
