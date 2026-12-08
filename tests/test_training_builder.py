import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from build_nyc311_training import build


class TrainingBuilderTests(unittest.TestCase):
    def setUp(self):
        self.ctx = tempfile.TemporaryDirectory()
        self.addCleanup(self.ctx.cleanup)
        self.folder = Path(self.ctx.name)
        self.spec = {"start":"2025-09-01","end_exclusive":"2025-09-02", "fields":
                     ["unique_key", "created_date", "closed_date", "status", "complaint_type", "borough", "open_data_channel_type"]}
        self.rows = [
            {"unique_key":"1", "created_date":"2025-09-01T01:00:00", "closed_date":"2025-09-04T02:00:00", "status":"Closed", "complaint_type":"Noise", "borough":"QUEENS", "open_data_channel_type":"PHONE"},
            {"unique_key":"2", "created_date":"2025-09-01T02:00:00", "closed_date":"2025-09-01T03:00:00", "status":"Closed", "complaint_type":"Noise", "borough":"QUEENS", "open_data_channel_type":"ONLINE"},
            {"unique_key":"3", "created_date":"2025-09-01T03:00:00", "closed_date":None, "status":"Open", "complaint_type":"Noise", "borough":"QUEENS", "open_data_channel_type":"ONLINE"},
        ]
        self.save()

    def save(self):
        (self.folder / "collection_spec.json").write_text(json.dumps(self.spec))
        b=b"".join(json.dumps(r).encode()+b"\n" for r in self.rows)
        (self.folder / "page_00000.jsonl").write_bytes(b)
        (self.folder / "manifest.json").write_text(json.dumps({"spec":self.spec,"status":"NYC311_COLLECTION_COMPLETED", "exhausted":True,"capped":False,"rows":len(self.rows),"pages":[{"file":"page_00000.jsonl","rows":len(self.rows),"sha256":hashlib.sha256(b).hexdigest()}]}))

    def test_closed_only_and_correct_labels(self):
        data, summary=build([self.folder])
        self.assertEqual([x["over_72h"] for x in data], [1,0])
        self.assertEqual(summary["excluded"]["not_closed_in_current_snapshot"],1)
        self.assertNotIn("unique_key",data[0])

    def test_checksum_guard(self):
        (self.folder/"page_00000.jsonl").write_text('changed')
        with self.assertRaisesRegex(ValueError,"checksum"):
            build([self.folder])

    def test_capped_rejected(self):
        m=json.loads((self.folder/"manifest.json").read_text());m["capped"]=True
        (self.folder/"manifest.json").write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,"incomplete or capped"):
            build([self.folder])

    def test_duplicate_record_guard(self):
        with self.assertRaisesRegex(ValueError,"Duplicate/missing"):
            build([self.folder,self.folder])

    def test_negative_duration_excluded(self):
        self.rows[0]["closed_date"]="2025-08-31T22:00:00";self.save()
        data,summary=build([self.folder])
        self.assertEqual(len(data),1)
        self.assertEqual(summary["excluded"]["closure_before_creation"],1)

if __name__=="__main__":unittest.main()
