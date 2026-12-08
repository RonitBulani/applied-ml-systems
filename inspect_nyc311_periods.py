"""Read-only cohort diagnostics by purchase/creation date; no modelling or network calls."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED = {'created_date','complaint_type','borough','channel','hour','weekday','month','over_72h'}

def inspect(folder: Path):
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    content = (folder / 'closed_requests.csv').read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != summary['csv_sha256']:
        raise ValueError('Training CSV checksum mismatch')
    counts = defaultdict(Counter)
    categories = defaultdict(Counter)
    seen = set()
    with (folder / 'closed_requests.csv').open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        if not EXPECTED.issubset(reader.fieldnames or []):
            raise ValueError('Missing expected columns')
        for row in reader:
            day = row['created_date'][:10]
            if not day or len(day) != 10:
                raise ValueError('Invalid creation date')
            if row['over_72h'] not in ('0', '1'):
                raise ValueError('Invalid label')
            counts[day]['rows'] += 1
            counts[day]['positive'] += int(row['over_72h'])
            categories[day][row['complaint_type']] += 1
            seen.add(day)
    if sum(x['rows'] for x in counts.values()) != summary['model_rows']:
        raise ValueError('Row-count mismatch with builder summary')
    if sum(x['positive'] for x in counts.values()) != summary['positive_rows']:
        raise ValueError('Positive-count mismatch with builder summary')
    report = {'status':'NYC311_PERIOD_DIAGNOSTICS',
              'input_csv_sha256':digest,
              'total_rows':summary['model_rows'],
              'total_positive':summary['positive_rows'],
              'overall_positive_rate':round(summary['positive_rows']/summary['model_rows'],4),
              'distinct_creation_days':len(seen),
              'periods':[
                  {'date':day, 'rows':v['rows'],'positive':v['positive'],
                   'positive_rate':round(v['positive']/v['rows'],4),
                   'top_complaint_types':categories[day].most_common(5)}
                   for day,v in sorted(counts.items())],
              'warning':'One day per year is for cross-period integration tests, not representative annual evaluation. Closed-only records have selection bias.'}
    return report

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir',type=Path,required=True)
    args=parser.parse_args()
    try:
        print(json.dumps(inspect(args.dataset_dir),indent=2))
    except (OSError,ValueError,KeyError,json.JSONDecodeError,ZeroDivisionError) as exc:
        parser.exit(1,'Diagnostics failed: '+str(exc)+'\n')
