"""Read-only diagnostic of NYC311 closed-cohort category signal and temporal composition.

Run: python diagnose_nyc311_category_signal.py --dataset-dir local_data/closed_cohort_three_weeks
No models are fitted; this is descriptive, not a new round of test-set selection.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


def run(folder):
    csv_path = folder / 'closed_requests.csv'
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    actual_sha = hashlib.file_digest(csv_path.open('rb'), 'sha256').hexdigest()
    if actual_sha != summary['csv_sha256']:
        raise ValueError('Dataset SHA-256 mismatch')
    cats = defaultdict(lambda: [0, 0])
    by_year = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    weekdays = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    counts = Counter()
    with csv_path.open('r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        required = {'created_date', 'complaint_type', 'over_72h'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Missing required columns')
        for row in reader:
            year = datetime.fromisoformat(row['created_date']).year
            if year not in (2024, 2025, 2026):
                raise ValueError('Unexpected year')
            target = int(row['over_72h'])
            if target not in (0, 1):
                raise ValueError('Invalid label')
            cat = row['complaint_type'] or 'UNKNOWN'
            wd = datetime.fromisoformat(row['created_date']).strftime('%A')
            by_year[year][cat][0] += 1
            by_year[year][cat][1] += target
            weekdays[year][wd][0] += 1
            weekdays[year][wd][1] += target
            counts[year] += 1
    if sum(counts.values()) != summary['model_rows']:
        raise ValueError('Row-count mismatch')
    def groups(d, min_n=0):
        return [{'group': k, 'n': n, 'late': pos, 'late_rate': round(pos/n, 4)}
                for k,(n,pos) in sorted(d.items(), key=lambda x: -x[1][0]) if n >= min_n]
    output = {'status':'NYC311_CATEGORY_DIAGNOSTIC','source_sha256':actual_sha,
              'purpose':'descriptive category/weekday check, not model selection',
              'periods':{str(y): {'rows':counts[y],
                    'top_categories':groups(by_year[y])[:15],
                    'weekday_rates':sorted(groups(weekdays[y]),key=lambda x: ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'].index(x['group'])),
                    'categories_with_at_least_100_records':len(groups(by_year[y],100))} for y in sorted(counts)},
              'category_overlap': {'new_in_2025':len(set(by_year[2025])-set(by_year[2024])),
                                   'new_in_2026_vs_2024':len(set(by_year[2026])-set(by_year[2024]))},
              'interpretation_warning':'Only September 1-7 of each year; closed-only data; complaint mix and weekday composition differ. Do not revise the previously selected model using 2026 results.'}
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args=parser.parse_args()
    try:
        result=run(args.dataset_dir)
        if args.output:
            if args.output.exists():
                raise ValueError('Output exists; refusing overwrite')
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(result,indent=2))
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        parser.exit(1, f'Diagnostic refused: {e}\n')

if __name__=='__main__':
    main()
