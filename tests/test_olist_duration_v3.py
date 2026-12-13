import csv
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from audit_olist_duration_v3 import audit, quantiles, validated_duration


class OlistDurationAuditTests(unittest.TestCase):
    def test_quantiles_empty(self):
        self.assertEqual(quantiles([])['n'],0)
    def test_quantiles_nearest_rank(self):
        self.assertEqual(quantiles([4,1,2,3])['median'],2)
        self.assertEqual(quantiles([4,1,2,3])['p90'],4)
    def test_duration_fractional_days(self):
        self.assertEqual(validated_duration(datetime(2020,1,1),datetime(2020,1,1,12)),0.5)
    def test_zero_duration_valid(self):
        d=datetime(2020,1,1)
        self.assertEqual(validated_duration(d,d),0)
    def test_negative_duration_rejected(self):
        self.assertIsNone(validated_duration(datetime(2020,1,2),datetime(2020,1,1)))
    def test_missing_duration_rejected(self):
        self.assertIsNone(validated_duration(None,datetime(2020,1,1)))
    def test_audit_preserves_calendar_lateness_and_maturity(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'olist_orders_dataset.csv'
            rows=[
                ['a','delivered','2017-06-01 10:00:00','2017-06-10 15:00:00','2017-06-10 00:00:00'],
                ['b','delivered','2017-07-01 00:00:00','2017-10-01 00:00:00','2017-08-01 00:00:00'],
                ['c','delivered','2017-09-01 00:00:00','2017-09-08 00:00:00','2017-09-07 00:00:00'],
                ['d','canceled','2017-09-01 00:00:00','','2017-09-07 00:00:00'],
            ]
            with p.open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f)
                w.writerow(['order_id','order_status','order_purchase_timestamp','order_delivered_customer_date','order_estimated_delivery_date'])
                w.writerows(rows)
            result=audit(td)
            self.assertEqual(result['eligibility']['eligible'],3)
            self.assertEqual(result['late_delivered_orders'],2)
            sep=result['development_folds'][0]
            self.assertEqual(sep['matured_eligible_delivered_train'],1)
            self.assertEqual(sep['eventually_delivered_but_not_matured_at_start'],1)
            self.assertEqual(sep['validation_eligible_delivered'],1)
            self.assertEqual(sep['validation_late'],1)
    def test_duplicate_order_refused(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'olist_orders_dataset.csv'
            with p.open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f)
                w.writerow(['order_id','order_status','order_purchase_timestamp','order_delivered_customer_date','order_estimated_delivery_date'])
                w.writerow(['same','delivered','2017-01-01','2017-01-02','2017-01-02'])
                w.writerow(['same','delivered','2017-01-01','2017-01-02','2017-01-02'])
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                audit(td)

if __name__ == '__main__':
    unittest.main()
