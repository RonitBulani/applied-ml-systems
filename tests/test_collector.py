import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from argparse import Namespace
from collect_nyc311 import build_params, cursor_of, validate_page, run, existing_pages

class CollectorTests(unittest.TestCase):
    def test_keyset_query(self):
        q=build_params('2025-09-01','2025-09-08',100,('2025-09-01T00:00:00','123'))
        self.assertIn('unique_key >',q['$where'])
        self.assertEqual(q['$order'],'created_date ASC, unique_key ASC')
    def test_drift_rejected(self):
        row={'unique_key':'1','created_date':'2025-09-01T00:00:00'}
        with self.assertRaises(ValueError): validate_page([row,row])
    def test_bad_cursor(self):
        with self.assertRaises(ValueError): cursor_of({'unique_key':'1','created_date':'bad'})
    def test_create_resume_and_guard(self):
        with TemporaryDirectory() as td:
            out=str(Path(td)/'sample')
            a=Namespace(start='2025-09-01',end='2025-09-08',page_size=2,max_rows=3,
                        pause_seconds=0,output=out,execute=True,resume=False)
            data=[{'unique_key':str(k),'created_date':f'2025-09-01T00:00:0{k}', 'complaint_type':'Noise'} for k in range(1,4)]
            def getter(params):
                where=params['$where']
                offset=0 if 'unique_key >' not in where else 2
                return data[offset:offset+int(params['$limit'])]
            x=run(a,getter=getter,sleeper=lambda _:None)
            self.assertEqual(x['rows'],3)
            self.assertTrue(x['capped'])
            self.assertEqual(existing_pages(Path(out))[1],3)
            with self.assertRaises(FileExistsError):run(a,getter=getter)
            a.resume=True
            with self.assertRaises(ValueError):run(a,getter=getter)
    def test_dry_run_no_files(self):
        with TemporaryDirectory() as td:
            out=str(Path(td)/'sample')
            a=Namespace(start='2025-09-01',end='2025-09-08',page_size=2,max_rows=3,
                        pause_seconds=0,output=out,execute=False,resume=False)
            self.assertEqual(run(a)['status'],'DRY_RUN')
            self.assertFalse(Path(out).exists())

if __name__=='__main__':unittest.main()
