import csv
import tempfile
import unittest
from pathlib import Path

from audit_olist_estimated_promise import audit, promise_band, summarize


class OlistEstimatedPromiseTests(unittest.TestCase):
    def test_bands_are_disjoint(self):
        expected = ["invalid", "00-07", "00-07", "08-14", "08-14",
                    "15-21", "15-21", "22-30", "22-30", "31+"]
        self.assertEqual(
            [promise_band(n) for n in (-1, 0, 7, 8, 14, 15, 21, 22, 30, 31)],
            expected,
        )

    def test_denominator_uses_usable_promises_only(self):
        from collections import Counter
        stats = summarize([7, 8, 9], Counter({"00-07": 1, "08-14": 2}))
        self.assertEqual(stats["band_shares"]["00-07"], 0.333333)
        self.assertEqual(stats["band_shares"]["08-14"], 0.666667)
        self.assertEqual(stats["median_promise_days"], 8)

    def test_all_orders_and_eligible_subpopulation_are_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "olist_orders_dataset.csv"
            columns = ["order_id", "order_status", "order_purchase_timestamp",
                       "order_delivered_customer_date", "order_estimated_delivery_date"]
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows([
                    dict(zip(columns, ("a", "delivered", "2018-01-01 14:00:00",
                                       "2018-01-11 12:00:00", "2018-01-08 00:00:00"))),
                    dict(zip(columns, ("b", "shipped", "2018-01-02 13:00:00",
                                       "", "2018-01-18 00:00:00"))),
                    dict(zip(columns, ("c", "delivered", "2018-02-01 13:00:00",
                                       "2018-02-04 00:00:00", "2018-02-09 00:00:00"))),
                ])
            result = audit(folder)
            jan = result["months"]["2018-01"]
            self.assertEqual(jan["orders_all_statuses"], 2)
            self.assertEqual(jan["all_statuses"]["orders_with_usable_promise"], 2)
            self.assertEqual(jan["eligible_delivered_only"]["orders_with_usable_promise"], 1)
            self.assertEqual(jan["eligible_delivered_only"]["late_by_band"]["00-07"], 1)
            self.assertEqual(jan["estimated_date_midnight_count"], 2)
            self.assertEqual(result["months"]["2018-02"]["eligible_delivered_only"]["late_by_band"]["08-14"], 0)


if __name__ == "__main__":
    unittest.main()
