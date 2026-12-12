"""Read-only disk-size benchmark for a verified bounded NYC 311 collection.

Reports only aggregates. No raw source rows are uploaded. A capped collection is
not a complete calendar period, and must never be extrapolated as representative.
"""
import argparse
import json
import os
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from audit_collected_nyc311 import audit
from build_nyc311_training import read_collection
from collect_nyc311 import FIELDS


def benchmark(folder, output):
    begin = time.monotonic()
    folder, output = Path(folder), Path(output)
    if output.exists():
        raise ValueError("Refusing to overwrite report")
    # This validates the immutable pages, hashes and aggregate label diagnostics.
    checked = audit(folder)
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    pages = manifest["pages"]
    schema = pa.schema([(name, pa.string()) for name in FIELDS])
    parquet_path = folder / "benchmark.parquet"
    if parquet_path.exists():
        raise ValueError("Refusing to overwrite Parquet")
    total_rows = 0
    with pq.ParquetWriter(parquet_path, schema=schema, compression="zstd") as writer:
        for page in pages:
            source = folder / page["file"]
            batch = []
            for line in source.open("r", encoding="utf-8"):
                if not line.strip():
                    continue
                record = json.loads(line)
                batch.append({name: None if record.get(name) is None else str(record[name]) for name in FIELDS})
                if len(batch) == 10000:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                    total_rows += len(batch)
                    batch.clear()
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                total_rows += len(batch)
    if total_rows != checked["records"]:
        raise ValueError("Row-count reconciliation failed")
    raw_bytes = sum((folder / page["file"]).stat().st_size for page in pages)
    parquet_bytes = parquet_path.stat().st_size
    report = {
        "status": "NYC311_CLOUD_STORAGE_BENCHMARK",
        "records": total_rows,
        "raw_jsonl_bytes": raw_bytes,
        "parquet_zstd_bytes": parquet_bytes,
        "bytes_per_row_parquet": round(parquet_bytes / total_rows, 2) if total_rows else None,
        "compression_ratio_raw_to_parquet": round(raw_bytes / parquet_bytes, 3) if parquet_bytes else None,
        "collection_complete": bool(manifest.get("exhausted") and not manifest.get("capped")),
        "requested_date_range": {
            "start": manifest["spec"]["start"],
            "end_exclusive": manifest["spec"]["end_exclusive"],
        },
        "notes": [
            "Only the eight selected NYC 311 fields are included.",
            "Capped results cover the first records chronologically, not a representative random sample.",
            "Source can change during pagination; benchmark is not a consistent snapshot.",
            "Parquet size excludes revision history, indexes, backup copies and ingestion metadata.",
            "No source records or parquet files are uploaded as workflow artifacts.",
        ],
        "elapsed_conversion_seconds": round(time.monotonic() - begin, 3),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--collection", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(benchmark(a.collection, a.output), indent=2))
