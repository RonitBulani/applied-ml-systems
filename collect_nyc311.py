"""Read-only NYC 311 bounded collector; stdlib only. Run `--help`.

Captures selected non-address fields into immutable JSONL pages. It does not
create a model or claim that the latest record values were known at creation.
"""
import argparse
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

URL = 'https://data.cityofnewyork.us/resource/erm2-nwe9.json'
FIELDS = ('unique_key', 'created_date', 'closed_date', 'complaint_type',
          'agency', 'borough', 'open_data_channel_type', 'status')
DATE_RE = re.compile(r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?$')


def date_arg(s):
    try:
        d = date.fromisoformat(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Use YYYY-MM-DD') from exc
    return d.isoformat()


def safe_literal(s):
    """Escape a SoQL string literal (no dynamic column names)."""
    if not isinstance(s, str) or len(s) > 100 or any(ord(c) < 32 for c in s):
        raise ValueError('Invalid cursor text')
    return "'" + s.replace("'", "''") + "'"


def build_params(start, end, limit, cursor=None):
    start_ts, end_ts = start + 'T00:00:00', end + 'T00:00:00'
    pred = f"created_date >= '{start_ts}' AND created_date < '{end_ts}'"
    if cursor:
        ts, key = cursor
        if not DATE_RE.fullmatch(ts):
            raise ValueError('Invalid cursor timestamp')
        pred += (' AND (created_date > ' + safe_literal(ts) +
                 ' OR (created_date = ' + safe_literal(ts) +
                 ' AND unique_key > ' + safe_literal(key) + '))')
    return {'$select': ','.join(FIELDS), '$where': pred,
            '$order': 'created_date ASC, unique_key ASC', '$limit': str(limit)}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def json_bytes(x):
    return (json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')


def fetch(params, *, attempts=4):
    url = URL + '?' + urlencode(params)
    headers = {'User-Agent': 'AppliedMLSystems-NYC311-Research/0.1', 'Accept': 'application/json'}
    token = os.environ.get('SOCRATA_APP_TOKEN')
    if token:
        headers['X-App-Token'] = token
    for attempt in range(attempts):
        try:
            with urlopen(Request(url, headers=headers), timeout=35) as response:
                result = json.load(response)
            if not isinstance(result, list):
                raise ValueError('Non-list API response')
            return result
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise
        except (TimeoutError, URLError):
            if attempt == attempts - 1:
                raise
        time.sleep(min(12, 2 ** attempt))
    raise RuntimeError('Unreachable retry state')


def cursor_of(record):
    ts, key = record.get('created_date'), record.get('unique_key')
    if not isinstance(ts, str) or not DATE_RE.fullmatch(ts) or not isinstance(key, str) or not key:
        raise ValueError('Missing or invalid cursor fields')
    return (ts, key)


def validate_page(records, last_cursor=None):
    out = []
    old = last_cursor
    for obj in records:
        if not isinstance(obj, dict):
            raise ValueError('Expected objects')
        rec = {f: obj.get(f) for f in FIELDS}
        cur = cursor_of(rec)
        if old is not None and cur <= old:
            raise ValueError('Ordering or duplicate-key drift across pages')
        old = cur
        out.append(rec)
    return out, old


def existing_pages(directory):
    pages = sorted(directory.glob('page_*.jsonl'))
    if [p.name for p in pages] != [f'page_{i:05d}.jsonl' for i in range(len(pages))]:
        raise ValueError('Page sequence missing or unexpected')
    last, count, hashes = None, 0, []
    for p in pages:
        b = p.read_bytes()
        records = [json.loads(line) for line in b.splitlines()]
        if not records:
            raise ValueError('Empty saved page')
        recs, last = validate_page(records, last)
        if b != b''.join(json_bytes(x) for x in recs):
            raise ValueError('Saved page is not canonical')
        count += len(recs)
        hashes.append({'file': p.name, 'rows': len(recs), 'sha256': sha(b)})
    return pages, count, last, hashes


def run(args, *, getter=fetch, sleeper=time.sleep):
    if args.end <= args.start:
        raise ValueError('End must be after start (exclusive)')
    if args.page_size < 1 or args.page_size > 5000:
        raise ValueError('page-size must be 1..5000')
    if args.max_rows < 0:
        raise ValueError('max-rows must be >= 0')
    root = Path(args.output)
    if root.exists() and not args.resume:
        raise FileExistsError('Destination exists; use a new directory or --resume')
    if args.resume and not root.is_dir():
        raise ValueError('Resume requires existing output directory')
    spec = {'source': URL, 'start': args.start, 'end_exclusive': args.end,
            'fields': list(FIELDS), 'page_size': args.page_size}
    if not args.execute:
        return {'status': 'DRY_RUN', 'spec': spec, 'max_rows': args.max_rows,
                'output': str(root), 'cloud_writes': False}
    root.mkdir(parents=True, exist_ok=True)
    spec_path = root / 'collection_spec.json'
    if spec_path.exists():
        if json.loads(spec_path.read_text('utf-8')) != spec:
            raise ValueError('Collection spec differs on resume')
    elif args.resume:
        raise ValueError('Missing spec; cannot resume')
    else:
        spec_path.write_bytes(json_bytes(spec))
    if (root / 'manifest.json').exists():
        raise ValueError('Completed collection already has manifest; refusing to rerun')
    pages, count, last, hashes = existing_pages(root)
    if args.max_rows and count > args.max_rows:
        raise ValueError('Saved rows exceed max-rows')
    request_count = 0
    exhausted = False
    while not args.max_rows or count < args.max_rows:
        limit = min(args.page_size, args.max_rows - count) if args.max_rows else args.page_size
        payload = getter(build_params(args.start, args.end, limit, last))
        request_count += 1
        records, new_last = validate_page(payload, last)
        if not records:
            exhausted = True
            break
        if len(records) > limit:
            raise ValueError('API exceeded requested limit')
        # Each downloaded page is immutable and written atomically. On resume,
        # already saved pages are validated before issuing a new API request.
        b = b''.join(json_bytes(x) for x in records)
        fname = f'page_{len(pages):05d}.jsonl'
        tmp = root / (fname + '.partial')
        if tmp.exists():
            raise ValueError('Abandoned partial page needs manual inspection')
        with tmp.open('xb') as f:
            f.write(b)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, root / fname)
        pages.append(root / fname)
        hashes.append({'file': fname, 'rows': len(records), 'sha256': sha(b)})
        count += len(records)
        last = new_last
        print('Saved', fname, 'rows', len(records), 'total', count, flush=True)
        if len(records) < limit:
            exhausted = True
            break
        sleeper(args.pause_seconds)
    # A capped run is an intentional truncated sample, not a complete interval.
    manifest = {'status': 'NYC311_COLLECTION_COMPLETED', 'spec': spec,
                'collected_at_utc': datetime.now(timezone.utc).isoformat(),
                'rows': count, 'pages': hashes,
                'cursor': list(last) if last else None,
                'exhausted': exhausted, 'max_rows': args.max_rows,
                'capped': args.max_rows > 0 and not exhausted and count >= args.max_rows,
                'notes': ['Records reflect extraction time, not guaranteed historical create-time snapshots.',
                          'No claim of population representativeness if capped.',
                          'No incident address, postcode, names or exact coordinates requested.',
                          'Source may update while collecting; cross-page snapshot consistency is not guaranteed.'],
                'cloud_writes': False}
    with (root / 'manifest.json').open('xb') as f:
        f.write(json_bytes(manifest))
    return {'status': manifest['status'], 'rows': count, 'pages': len(pages),
            'exhausted': exhausted, 'capped': manifest['capped'], 'output': str(root)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', type=date_arg, default='2025-09-01')
    p.add_argument('--end', type=date_arg, default='2025-09-08', help='Exclusive end date')
    p.add_argument('--output', default='local_data/nyc311_2025_09_week1')
    p.add_argument('--page-size', type=int, default=1000)
    p.add_argument('--max-rows', type=int, default=3000, help='0 downloads all rows in interval')
    p.add_argument('--pause-seconds', type=float, default=0.3)
    p.add_argument('--execute', action='store_true', help='Actually fetch public API data')
    p.add_argument('--resume', action='store_true', help='Continue immutable pages after interruption')
    args = p.parse_args()
    try:
        print(json.dumps(run(args), indent=2))
    except (ValueError, FileExistsError, OSError, HTTPError, URLError) as exc:
        p.exit(1, 'Collection stopped: ' + str(exc) + '\n')


if __name__ == '__main__':
    main()
