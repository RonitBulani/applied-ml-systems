"""Read-only Olist delivered-duration target feasibility audit.

Descriptive retrospective delivered-only population. Outcome timestamps are never
proposed as purchase-time model inputs. Does not run a model or write to MLflow.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from audit_olist import classify_delivery, parse_date
from evaluate_olist_rolling_origin_v3 import MONTHS
from evaluate_olist_windows import PURCHASE_GAP_DAYS, fold_boundaries

REQUIRED = {'order_id','order_status','order_purchase_timestamp',
            'order_delivered_customer_date','order_estimated_delivery_date'}


def quantiles(values):
    """Nearest-rank empirical quantiles, without exposing row-level data."""
    if not values:
        return {'n': 0, 'median': None, 'p90': None, 'p95': None, 'p99': None, 'max': None}
    values = sorted(values)
    def q(p):
        return round(values[max(0, math.ceil(p * len(values)) - 1)], 3)
    return {'n': len(values), 'median':q(.5), 'p90':q(.90), 'p95':q(.95),
            'p99':q(.99), 'max':round(values[-1],3)}


def validated_duration(purchase, delivery):
    if purchase is None or delivery is None or delivery < purchase:
        return None
    seconds = (delivery-purchase).total_seconds()
    if not math.isfinite(seconds):
        raise ValueError('Nonfinite duration')
    return seconds / 86400.0


def audit(folder):
    path = Path(folder) / 'olist_orders_dataset.csv'
    counts = Counter()
    status_counts = Counter()
    cases = []
    years = defaultdict(list)
    invalid_duration = Counter()
    seen = set()
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError('Missing order columns: ' + str(sorted(missing)))
        for row in reader:
            ident = row['order_id']
            if not ident or ident in seen:
                raise ValueError('Duplicate or missing order id')
            seen.add(ident)
            counts['orders'] += 1
            status = (row['order_status'] or '').strip().lower() or 'UNKNOWN'
            status_counts[status] += 1
            reason, late = classify_delivery(row)
            counts['eligibility_'+reason] += 1
            purchase = parse_date(row['order_purchase_timestamp'])
            delivery = parse_date(row['order_delivered_customer_date'])
            estimate = parse_date(row['order_estimated_delivery_date'])
            duration = validated_duration(purchase, delivery)
            if reason != 'eligible':
                if status == 'delivered' and duration is None:
                    invalid_duration['delivered_invalid_or_negative_duration'] += 1
                continue
            if duration is None or estimate is None or purchase is None or delivery is None:
                raise ValueError('Eligible delivery inconsistent with duration prerequisites')
            promised = (estimate.date() - purchase.date()).days
            if promised < 0:
                raise ValueError('Eligible order has negative calendar promised horizon')
            years[str(purchase.year)].append(duration)
            cases.append((purchase, delivery, duration, promised, bool(late)))
    if not cases:
        raise ValueError('No eligible deliveries')
    months = []
    for month in MONTHS:
        start, end, cutoff = fold_boundaries(month, PURCHASE_GAP_DAYS)
        val = [c for c in cases if start <= c[0] < end]
        train = [c for c in cases if c[0] < cutoff and c[1] < start]
        cutoff_candidates = [c for c in cases if c[0] < cutoff]
        late = sum(c[4] for c in val)
        months.append({
            'month':month,
            'validation_eligible_delivered':len(val),
            'validation_late':late,
            'validation_late_rate':round(late/len(val),6) if val else None,
            'validation_delivery_duration_days':quantiles([c[2] for c in val]),
            'validation_promised_calendar_days':quantiles([c[3] for c in val]),
            'training_purchase_cutoff_exclusive':cutoff.isoformat(),
            'training_delivery_known_before_exclusive':start.isoformat(),
            'retrospective_candidate_purchases_before_gap':len(cutoff_candidates),
            'matured_eligible_delivered_train':len(train),
            'eventually_delivered_but_not_matured_at_start':len(cutoff_candidates)-len(train),
            'maturity_selection_warning':'Retrospective eligible population; does not count non-delivered orders and must not be used to estimate real-world censoring',
        })
    return {
        'status':'OLIST_V3_DELIVERED_DURATION_TARGET_FEASIBILITY',
        'scope':'Descriptive audit only; order-level retrospective delivered-only target; no model fits',
        'orders_total':counts['orders'],
        'order_statuses':dict(sorted(status_counts.items())),
        'eligibility':{k.removeprefix('eligibility_'):v for k,v in sorted(counts.items()) if k.startswith('eligibility_')},
        'eligible_delivered_duration_days':quantiles([c[2] for c in cases]),
        'promised_calendar_days':quantiles([c[3] for c in cases]),
        'late_delivered_orders':sum(c[4] for c in cases),
        'duration_zero_days':sum(c[2] == 0 for c in cases),
        'duration_over_60_days':sum(c[2] > 60 for c in cases),
        'duration_over_120_days':sum(c[2] > 120 for c in cases),
        'delivered_invalid_duration_cases':dict(sorted(invalid_duration.items())),
        'purchase_year_duration':{year:quantiles(vals) for year, vals in sorted(years.items())},
        'development_folds':months,
        'target_definitions':{
            'duration':'(actual delivered customer timestamp - purchase timestamp) in continuous days',
            'lateness':'actual delivery CALENDAR DATE > estimated delivery CALENDAR DATE',
            'important_distinction':'Calendar-date lateness cannot always be reconstructed by comparing fractional duration to integer promised days.',
        },
        'modelling_feasibility':{
            'delivered_only_duration_regression':'Research-feasible after fitting only matured historical delivery outcomes',
            'quantile_regression':'Research-feasible for delivered-only target; evaluate pinball loss and empirical interval coverage by month',
            'all_order_survival_or_competing_risks':'Not yet established: require a defensible observation-end date and distinct non-delivery event meanings',
            'prediction_cutoff':'Purchase time; never include approval, shipment, delivery or review signals unavailable at purchase',
        },
        'limitations':[
            'Outcome times and eligibility observed retrospectively; delivered-only population has selection bias.',
            'Historical training maturity excludes deliveries not known by fold start even if purchased before gap.',
            'Maturity counts inside retrospectively eligible cases are not unbiased estimates of available real-time events.',
            'Estimated promised delivery date has no confirmed creation time; use provisionally only.',
            'No June-August 2018 outcome stratification; no model training, saved artifacts or MLflow writes.',
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('local_data/olist_raw'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    try:
        if a.output.exists():
            raise ValueError('Refusing to overwrite existing report')
        result = audit(a.data_dir)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open('x', encoding='utf-8') as out:
            json.dump(result,out,indent=2)
            out.write('\n')
        print(json.dumps({
            'status':result['status'],
            'eligible_delivered_duration_days':result['eligible_delivered_duration_days'],
            'promised_calendar_days':result['promised_calendar_days'],
            'late_delivered_orders':result['late_delivered_orders'],
            'development_folds':[{k:v for k,v in fold.items() if k in ('month','validation_eligible_delivered','validation_late_rate','matured_eligible_delivered_train','eventually_delivered_but_not_matured_at_start')} for fold in result['development_folds']],
            'output':str(a.output),
        },indent=2))
    except (OSError,ValueError,TypeError,KeyError,csv.Error) as exc:
        p.exit(1,'Olist duration feasibility audit refused: '+str(exc)+'\n')

if __name__ == '__main__':
    main()
