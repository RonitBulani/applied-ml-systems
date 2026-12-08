"""Offline audit of immutable NYC 311 collection pages; never trains or publishes.

Run: python audit_collected_nyc311.py --collection local_data/nyc311_2025_09_week1
Outputs aggregate JSON to stdout; --output saves a create-only report.
"""
import argparse
from collections import Counter
from datetime import datetime, timedelta
import json
from pathlib import Path

from collect_nyc311 import existing_pages, cursor_of, sha


def parse_dt(text):
    if not isinstance(text, str) or not text:
        return None
    try:
        return datetime.fromisoformat(text.replace('Z', '+00:00')).replace(tzinfo=None)
    except ValueError:
        return None


def classify(row, collected_at, hours=72):
    created, closed = parse_dt(row.get('created_date')), parse_dt(row.get('closed_date'))
    status = (row.get('status') or '').strip().lower()
    if created is None or created > collected_at:
        return 'unknown', 'bad_created_date'
    if closed is not None:
        if closed < created or closed > collected_at:
            return 'unknown', 'invalid_closed_date'
        if status != 'closed':
            return 'unknown', 'nonclosed_with_closed_date'
        return ('over_72h' if closed - created > timedelta(hours=hours) else 'within_72h'), None
    if row.get('closed_date'):
        return 'unknown', 'unparseable_closed_date'
    if status == 'closed':
        return 'unknown', 'closed_without_closed_date'
    if collected_at - created > timedelta(hours=hours):
        # Current status at collection can establish threshold breached, not the
        # status at creation; reopened cases may need further investigation.
        return 'over_72h', 'open_case_assumed_active'
    return 'unknown', 'outcome_not_mature'


def audit(path):
    path = Path(path)
    spec = json.loads((path / 'collection_spec.json').read_text(encoding='utf-8'))
    manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
    if spec != manifest['spec']:
        raise ValueError('Collection spec/manifest drift')
    pages, total, cursor, hashes = existing_pages(path)
    if hashes != manifest['pages'] or total != manifest['rows']:
        raise ValueError('Page SHA-256 or row counts differ from manifest')
    if list(cursor) != manifest['cursor']:
        raise ValueError('Final cursor mismatch')
    if manifest.get('capped') and manifest.get('exhausted'):
        raise ValueError('Manifest contradictory capped/exhausted')
    collected_at = parse_dt(manifest['collected_at_utc'])
    if collected_at is None:
        raise ValueError('Invalid collection timestamp')
    ids, labels, flags, months, statuses, agencies = set(), Counter(), Counter(), Counter(), Counter(), Counter()
    first, last = None, None
    for page in pages:
        for line in page.read_bytes().splitlines():
            row = json.loads(line)
            key = row['unique_key']
            if key in ids:
                raise ValueError('Duplicate request ID across pages')
            ids.add(key)
            ts, _ = cursor_of(row)
            first = ts if first is None else first
            last = ts
            label, flag = classify(row, collected_at)
            labels[label] += 1
            if flag:
                flags[flag] += 1
            statuses[row.get('status') or 'UNKNOWN'] += 1
            agencies[row.get('agency') or 'UNKNOWN'] += 1
            months[ts[:7]] += 1
    known = labels['over_72h'] + labels['within_72h']
    return {
        'status': 'NYC311_OFFLINE_COLLECTION_AUDIT',
        'records': total,
        'verified_pages': len(pages),
        'unique_request_ids': len(ids),
        'first_created_at': first,
        'last_created_at': last,
        'labels_retrospective': dict(sorted(labels.items())),
        'known_positive_rate': round(labels['over_72h'] / known, 5) if known else None,
        'quality_flags': dict(sorted(flags.items())),
        'status_counts': dict(statuses.most_common()),
        'top_agencies': dict(agencies.most_common(8)),
        'created_month_counts': dict(sorted(months.items())),
        'capped': bool(manifest.get('capped')),
        'exhausted': bool(manifest.get('exhausted')),
        'sample_not_representative': bool(manifest.get('capped')),
        'prediction_time_features_verified': False,
        'notes': [
            'Retrospective label is based on collection-time status, not original as-of event snapshots.',
            'Open-case breaches assume status reflects continuous unresolved state; inspect reopenings before final training.',
            'No row-level or incident-level data is written by this audit.',
            'Do not treat capped early-date extraction as a representative sample.',
        ],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--collection', required=True, type=Path)
    ap.add_argument('--output', type=Path, help='Optional new aggregate JSON file, never overwrites')
    args = ap.parse_args()
    report = audit(args.collection)
    content = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as f:
            f.write(content)
    print(content, end='')


if __name__ == '__main__':
    main()
