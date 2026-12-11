import unittest

from audit_olist_features import numeric_status


class OlistFeatureAuditTests(unittest.TestCase):
    def test_valid_numbers(self):
        self.assertEqual(numeric_status("0"), "valid")
        self.assertEqual(numeric_status(" 12.40 "), "valid")

    def test_missing_number(self):
        self.assertEqual(numeric_status(""), "missing")

    def test_invalid_number(self):
        self.assertEqual(numeric_status("not-a-number"), "invalid")

    def test_negative_number(self):
        self.assertEqual(numeric_status("-1"), "negative")

    def test_nonfinite_number(self):
        self.assertEqual(numeric_status("NaN"), "nonfinite")


if __name__ == "__main__":
    unittest.main()
