import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import nasa_cmapss as nasa


def row(unit, cycle, last="1"):
    return f"{unit} {cycle} " + "0 " * 23 + str(last) + "  \r\n"


class TrainingTests(unittest.TestCase):
    def test_engine_boundaries(self):
        a, b = nasa.parse_training([row(1, 1), row(2, 1, 9)], "FD001")
        self.assertEqual((a.subset, a.unit, b.unit), ("FD001", 1, 2))
        self.assertEqual(len(a.readings[0]), 24)
        self.assertEqual(b.history(1, 1)[0][-1], 9)
        with self.assertRaises(ValueError):
            b.history(1, 2)

    def test_sequence(self):
        for sequence in [[], [(0, 1)], [(2, 1)], [(1, 2)], [(1, 1), (1, 1)],
                         [(1, 1), (1, 3)], [(1, 1), (2, 2)],
                         [(1, 1), (2, 1), (1, 2)]]:
            with self.subTest(sequence=sequence), self.assertRaises(ValueError):
                nasa.parse_training([row(*pair) for pair in sequence], "FD001")

    def test_invalid_fields(self):
        for line in ["", "1 1", row(1, 1) + " 2", row(1.5, 1), row(1, "1.1"),
                     row(1, 1, "nan"), row(1, 1, "-inf"), row(1, 1, "bad"),
                     row(1, 1).replace("0 ", "inf ", 1)]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                nasa.parse_training([line], "FD001")

    def test_unknown_subset(self):
        with self.assertRaises(ValueError):
            nasa.parse_training([row(1, 1)], "FD005")

    def test_history_ignores_future(self):
        prefix = [row(1, i, i) for i in range(1, 22)]
        a, = nasa.parse_training(prefix, "FD001")
        b, = nasa.parse_training(prefix + [row(1, 22, 999)], "FD001")
        self.assertEqual(a.history(21), b.history(21))
        self.assertEqual([r[-1] for r in b.history(21)], list(range(2, 22)))
        for args in [(19,), (23,), (20, 0), (20, -1), (20.5,), (20, True)]:
            with self.assertRaises(ValueError):
                b.history(*args)

    def test_digest_before_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.zip"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                list(nasa.load_training(path))

    def test_training_members_only(self):
        buf = io.BytesIO()
        with ZipFile(buf, "w") as archive:
            for name in nasa.ENGINE_COUNTS:
                archive.writestr(f"train_{name}.txt", row(1, 1))
        digest = hashlib.sha256(buf.getvalue()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.object(nasa, "ARCHIVE_SHA256", digest):
            path = Path(tmp) / "sample.zip"
            path.write_bytes(buf.getvalue())
            with self.assertRaisesRegex(ValueError, "engine count"):
                list(nasa.load_training(path))
            with patch.dict(nasa.ENGINE_COUNTS, dict.fromkeys(nasa.ENGINE_COUNTS, 1)):
                groups = dict(nasa.load_training(path))
            self.assertEqual(set(groups), set(nasa.ENGINE_COUNTS))
            for name, group in groups.items():
                self.assertEqual((group[0].subset, group[0].unit), (name, 1))
