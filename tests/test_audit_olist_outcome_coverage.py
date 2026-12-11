import csv
import tempfile
import unittest
from pathlib import Path

from audit_olist_outcome_coverage import audit, day_bin, rate


class OlistOutcomeCoverageTests(unittest.TestCase):
    def test_bands(self):
        self.assertEqual(
            [day_bin(x) for x in (-1, 0, 7, 8, 14, 15, 30, 31, 60, 61)],
            ["negative", "0-7", "0-7", "8-14", "8-14",
             "15-30", "15-30", "31-60", "31-60", "61+"],
        )

    def test_rate_denominator(self):
        self.assertEqual(rate(2, 4), 0.5)
        self.assertIsNone(rate(2, 0))

    def test_month_level_denominators_and_outcome_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "olist_orders_dataset.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                columns = [
                    "order_id", "order_status", "order_purchase_timestamp",
                    "order_delivered_customer_date", "order_estimated_delivery_date",
                ]
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows([
                    dict(zip(columns, ("a", "delivered", "2018-01-01 12:00:00",
                                       "2018-01-10 12:00:00", "2018-01-09 00:00:00"))),
                    dict(zip(columns, ("b", "shipped", "2018-01-02 12:00:00",
                                       "", "2018-01-20 00:00:00"))),
                    dict(zip(columns, ("c", "delivered", "2018-02-01 12:00:00",
                                       "2018-02-03 12:00:00", "2018-02-03 00:00:00"))),
                ])
            report = audit(tmp)
            jan = report["months"]["2018-01"]
            feb = report["months"]["2018-02"]
            self.assertEqual(jan["orders"], 2)
            self.assertEqual(jan["eligible"], 1)
            self.assertEqual(jan["eligible_late"], 1)
            self.assertEqual(jan["eligible_share_of_all_orders"], 0.5)
            self.assertEqual(jan["late_rate_among_eligible"], 1.0)
            self.assertEqual(jan["missing_actual_share_of_all_orders"], 0.5)
            self.assertEqual(feb["late_rate_among_eligible"], 0.0)
            self.assertNotIn("delivery_lag_days", jan)


if __name__ == "__main__":
    unittest.main()
