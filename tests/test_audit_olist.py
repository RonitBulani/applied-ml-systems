import unittest
from audit_olist import classify_delivery


class OlistAuditTests(unittest.TestCase):
    def case(self, status="delivered", purchase="2018-01-01 10:00:00",
             actual="2018-01-03 15:00:00", estimated="2018-01-03 00:00:00"):
        return {
            "order_status": status,
            "order_purchase_timestamp": purchase,
            "order_delivered_customer_date": actual,
            "order_estimated_delivery_date": estimated,
        }

    def test_same_estimated_day_is_on_time(self):
        self.assertEqual(classify_delivery(self.case()), ("eligible", False))

    def test_after_estimated_day_is_late(self):
        self.assertEqual(classify_delivery(self.case(actual="2018-01-04 08:00:00")), ("eligible", True))

    def test_non_delivered_order_is_excluded(self):
        self.assertEqual(classify_delivery(self.case(status="canceled")), ("not_delivered_status", None))

    def test_missing_actual_date_is_excluded(self):
        self.assertEqual(classify_delivery(self.case(actual="")), ("missing_or_invalid_actual_delivery", None))

    def test_delivery_before_purchase_is_excluded(self):
        self.assertEqual(classify_delivery(self.case(actual="2017-12-31 15:00:00")), ("delivery_before_purchase", None))

    def test_invalid_estimate_is_excluded(self):
        self.assertEqual(classify_delivery(self.case(estimated="2017-12-31 00:00:00")), ("estimate_before_purchase", None))


if __name__ == "__main__":
    unittest.main()
