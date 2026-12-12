import csv
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from audit_olist_calibration_maturity import audit, count_cohort


def example(purchase, actual, status="delivered", late=False):
    return {
        "purchase": datetime.fromisoformat(purchase),
        "actual": datetime.fromisoformat(actual) if actual else None,
        "status": status,
        "reason": "eligible" if status == "delivered" else "not_delivered_status",
        "late": int(late) if status == "delivered" else None,
    }


class OlistCalibrationMaturityTests(unittest.TestCase):
    def test_matured_and_pending_outcomes_reconcile(self):
        rows = [
            example("2018-02-04", "2018-02-10", late=False),
            example("2018-02-05", "2018-03-10", late=True),
            example("2018-02-06", "2018-02-27", late=True),
            example("2018-02-07", None, status="shipped"),
            example("2018-01-29", "2018-02-03", late=True),
        ]
        report = count_cohort(rows, "2018-03")
        self.assertEqual(report["all_purchased_orders"], 4)
        self.assertEqual(report["eventually_eligible_delivered"], 3)
        self.assertEqual(report["eligible_matured_by_cutoff"], 2)
        self.assertEqual(report["eligible_not_matured_at_cutoff"], 1)
        self.assertEqual(report["eligible_matured_late"], 1)
        self.assertEqual(report["eligible_not_matured_eventually_late"], 1)
        self.assertEqual(report["retrospective_other_status"], 1)

    def test_unknown_archive_cutoff_and_fixed_months(self):
        with self.assertRaises(ValueError):
            audit(".", months=("2018-08",))

    def test_csv_audit_with_status_and_actual_timestamp(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "olist_orders_dataset.csv"
            cols = ["order_id", "order_status", "order_purchase_timestamp",
                    "order_delivered_customer_date", "order_estimated_delivery_date"]
            with path.open("w", newline="", encoding="utf-8") as stream:
                w = csv.DictWriter(stream, fieldnames=cols)
                w.writeheader()
                w.writerow(dict(zip(cols, (
                    "a", "delivered", "2018-02-01 12:00:00",
                    "2018-02-10 12:00:00", "2018-02-08 00:00:00"
                ))))
                w.writerow(dict(zip(cols, (
                    "b", "delivered", "2018-02-02 12:00:00",
                    "2018-03-05 12:00:00", "2018-02-15 00:00:00"
                ))))
                w.writerow(dict(zip(cols, (
                    "c", "shipped", "2018-02-03 12:00:00",
                    "", "2018-02-20 00:00:00"
                ))))
            result = audit(folder)
            self.assertEqual(result["archive_order_count"], 3)
            march = next(c for c in result["cohorts"] if c["validation_month"] == "2018-03")
            self.assertEqual(march["all_purchased_orders"], 3)
            self.assertEqual(march["eventually_eligible_delivered"], 2)
            self.assertEqual(march["eligible_matured_by_cutoff"], 1)
            self.assertEqual(march["eligible_not_matured_at_cutoff"], 1)
            self.assertEqual(march["eligible_matured_late"], 1)
            self.assertEqual(march["eligible_not_matured_eventually_late"], 1)


if __name__ == "__main__":
    unittest.main()
