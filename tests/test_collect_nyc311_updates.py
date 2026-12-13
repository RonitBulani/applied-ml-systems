import json
import tempfile
import unittest
from pathlib import Path

from collect_nyc311_updates import cursor_of, query, run, validate

START = '2026-12-10T00:00:00'
END = '2026-12-11T00:00:00'


def row(i, timestamp='2026-12-10T01:00:00'):
    return {':id': f'row{i:03d}', ':updated_at': timestamp, 'unique_key': str(i),
            'created_date': '2025-09-01T01:00:00', 'status': 'Closed'}


class UpdateProbeTests(unittest.TestCase):
    def test_bounded_offset_query_with_stable_server_sort(self):
        p = query(START, END, 10, offset=20)
        self.assertEqual(p['$offset'], '20')
        self.assertEqual(p['$order'], ':updated_at ASC, :id ASC')
        self.assertIn(':updated_at', p['$select'])
        self.assertNotIn(':id >', p['$where'])
        with self.assertRaises(ValueError):
            query(START, END, 10, ('2026-12-10T01:00:00', 'row001'))
        with self.assertRaises(ValueError):
            query(START, END, 10, offset=-1)

    def test_query_rejects_invalid_timestamp_and_inverted_range(self):
        with self.assertRaises(ValueError): query('bad', END, 10)
        with self.assertRaises(ValueError): query(END, START, 10)

    def test_cursor_rejects_missing_row_id(self):
        with self.assertRaises(ValueError): cursor_of({':updated_at': START})

    def test_validate_drift_and_out_of_bounds(self):
        # Opaque IDs may not sort in Python's lexicographic order.
        self.assertEqual(validate([row(2), row(1)]), ('2026-12-10T01:00:00', 'row001'))
        with self.assertRaises(ValueError): validate([row(2, '2026-12-10T02:00:00'), row(1)])
        with self.assertRaises(ValueError): validate([row(1, END)], start=START, end=END)

    def test_same_timestamp_opaque_id_order_and_duplicate_rejection(self):
        same_time = '2026-12-10T01:00:00'
        a = {**row(1), ':id': 'z2'}
        b = {**row(2), ':id': 'a10'}
        self.assertEqual(validate([a, b]), (same_time, 'a10'))
        with self.assertRaises(ValueError):
            validate([a, b, a])
        with self.assertRaises(ValueError):
            validate([a], last=(same_time, 'z2'))

    def test_duplicate_cursor_across_pages_rejected(self):
        a = row(1)
        b = row(2)
        calls = iter([[a], [b], [a]])
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                run(START, END, Path(temp)/'data', page_size=1, max_rows=5,
                    getter=lambda _: next(calls))

    def test_empty_complete_proposes_but_does_not_promote(self):
        with tempfile.TemporaryDirectory() as temp:
            result = run(START, END, Path(temp)/'data', getter=lambda _: [])
            self.assertTrue(result['exhausted'])
            self.assertEqual(result['checkpoint_proposal'], END)
            self.assertFalse(result['checkpoint_promoted'])

    def test_capped_never_proposes_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            result = run(START, END, Path(temp)/'data', max_rows=2,
                         getter=lambda _: [row(1), row(2)])
            self.assertEqual(result['records'], 2)
            self.assertTrue(result['capped'])
            self.assertIsNone(result['checkpoint_proposal'])

    def test_successful_page_checksums_and_pagination(self):
        values = [row(1), row(2), row(3, '2026-12-10T03:00:00')]
        def getter(p):
            offset = int(p['$offset'])
            return values[offset:offset+int(p['$limit'])]
        with tempfile.TemporaryDirectory() as temp:
            result = run(START, END, Path(temp)/'data', max_rows=10, page_size=2, getter=getter)
            self.assertEqual(result['records'], 3)
            self.assertTrue(result['exhausted'])
            self.assertEqual(len(result['pages']), 2)
            self.assertTrue((Path(temp)/'data'/'manifest.json').is_file())

    def test_duplicate_key_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                run(START, END, Path(temp)/'data', getter=lambda _: [row(1), {**row(2), 'unique_key':'1'}])

    def test_existing_directory_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileExistsError): run(START, END, temp, getter=lambda _: [])

    def test_limit_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError): run(START, END, Path(temp)/'data', max_rows=0)

if __name__ == '__main__':
    unittest.main()
