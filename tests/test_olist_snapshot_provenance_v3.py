import csv
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from audit_olist_snapshot_provenance_v3 import audit, timing

ORDER_COLUMNS = ['order_id', 'order_status', 'order_purchase_timestamp', 'order_approved_at',
                 'order_delivered_carrier_date', 'order_delivered_customer_date',
                 'order_estimated_delivery_date']
ITEM_COLUMNS = ['order_id', 'order_item_id', 'shipping_limit_date']


def write(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out)
        writer.writerow(fields)
        writer.writerows(rows)


class SnapshotProvenanceTests(unittest.TestCase):
    def test_missing_timestamp(self):
        self.assertEqual(timing('', datetime(2017, 1, 1)), 'missing')

    def test_invalid_timestamp(self):
        self.assertEqual(timing('bad', datetime(2017, 1, 1)), 'invalid')

    def test_before_and_after(self):
        p = datetime(2017, 1, 2)
        self.assertEqual(timing('2017-01-01', p), 'before_purchase')
        self.assertEqual(timing('2017-01-03', p), 'after_purchase')

    def test_same_time(self):
        self.assertEqual(timing('2017-01-02', datetime(2017, 1, 2)), 'at_purchase')

    def test_missing_purchase(self):
        self.assertEqual(timing('2017-01-02', None), 'purchase_invalid')

    def test_audit_cannot_claim_censoring(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            write(folder/'olist_orders_dataset.csv', ORDER_COLUMNS, [
                ['a', 'delivered', '2017-09-01', '2017-09-02', '2017-09-03', '2017-09-08', '2017-09-15'],
                ['b', 'shipped', '2018-07-01', '', '', '', '2018-08-01']])
            write(folder/'olist_order_items_dataset.csv', ITEM_COLUMNS,
                  [['a', '1', '2017-09-04'], ['b', '1', '2018-07-03']])
            result = audit(folder)
            self.assertEqual(result['orders_total'], 2)
            self.assertEqual(result['development_before_2018_june_final_status_counts'], {'delivered': 1})
            self.assertEqual(result['source_timestamp_relations_to_purchase']['order_approved_at']['after_purchase'], 1)
            self.assertFalse(result['historical_snapshot_feasibility']['verified_order_status_event_history'])
            self.assertIsNone(result['historical_snapshot_feasibility']['defensible_all_order_censoring_cutoff'])

    def test_duplicate_order_refused(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            row = ['a', 'delivered', '2017-09-01', '', '', '', '']
            write(folder/'olist_orders_dataset.csv', ORDER_COLUMNS, [row, row])
            write(folder/'olist_order_items_dataset.csv', ITEM_COLUMNS, [])
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                audit(folder)

    def test_missing_required_column_refused(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            write(folder/'olist_orders_dataset.csv', ['order_id'], [['a']])
            with self.assertRaisesRegex(ValueError, 'missing fields'):
                audit(folder)

if __name__ == '__main__':
    unittest.main()
