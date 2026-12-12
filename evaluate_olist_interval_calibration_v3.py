"""Read-only, prequential Olist quantile-interval calibration development study.

Each month uses only its *preceding* validation month's out-of-fold quantile
predictions, and only records delivered before the current month begins.
The first month is a no-calibration warm-up. No deployment guarantees.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_pinball_loss

from evaluate_olist_duration_quantiles_v3 import (
    HGB_PARAMETERS, QUANTILES, VARIANT, boosted_estimator, boosted_frame,
    load_duration_cases,
)
from evaluate_olist_rolling_origin_v3 import MONTHS, indices
from evaluate_olist_windows import PURCHASE_GAP_DAYS
from olist_geo_model_features_v3 import GEO_FIRST_COLUMN, GEO_NAMES

ALPHA = 0.20
MIN_CALIBRATION = 100


def conformal_radius(y, lower, upper, alpha=ALPHA):
    """Finite-sample split-conformal score quantile; non-negative expansion."""
    y, lower, upper = (np.asarray(z, dtype=float) for z in (y, lower, upper))
    if not (len(y) == len(lower) == len(upper)) or not len(y):
        raise ValueError('Empty or unequal calibration arrays')
    if not (np.isfinite(y).all() and np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError('Nonfinite calibration values')
    if np.any(lower > upper) or np.any(lower < 0) or np.any(upper < 0):
        raise ValueError('Invalid calibration interval')
    if not (0 < alpha < 1):
        raise ValueError('Invalid alpha')
    scores = np.maximum.reduce([lower - y, y - upper, np.zeros(len(y))])
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if rank > len(scores):
        return float('inf')
    return float(np.partition(scores, rank - 1)[rank - 1])


def calibrate(lower, upper, radius):
    lower, upper = (np.asarray(z, dtype=float) for z in (lower, upper))
    if lower.shape != upper.shape or not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError('Invalid interval shape or values')
    if np.any(lower > upper) or radius < 0 or not np.isfinite(radius):
        raise ValueError('Invalid interval or radius')
    return np.maximum(0., lower - radius), upper + radius


def interval_metrics(y, lower, upper):
    y, lower, upper = (np.asarray(z, dtype=float) for z in (y, lower, upper))
    if not (len(y) == len(lower) == len(upper)) or not len(y):
        raise ValueError('Invalid interval length')
    if not (np.isfinite(y).all() and np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError('Nonfinite interval')
    if np.any(lower > upper) or np.any(lower < 0):
        raise ValueError('Invalid interval bounds')
    return {
        'coverage': round(float(np.mean((y >= lower) & (y <= upper))), 6),
        'mean_width_days': round(float(np.mean(upper - lower)), 6),
        'below_lower_rate': round(float(np.mean(y < lower)), 6),
        'above_upper_rate': round(float(np.mean(y > upper)), 6),
        'q10_pinball_days': round(float(mean_pinball_loss(y, lower, alpha=.1)), 6),
        'q90_pinball_days': round(float(mean_pinball_loss(y, upper, alpha=.9)), 6),
    }


def month_start(month):
    from datetime import datetime
    return datetime.strptime(month, '%Y-%m')


def matured_previous_indices(cases, previous_indices, current_start):
    """Previous month's validation rows with completed deliveries by current start."""
    return np.asarray([i for i in previous_indices if cases[i][1] < current_start], dtype=int)


def mean_of(rows, key):
    if not rows:
        raise ValueError('Empty fold list')
    return {k: round(float(np.mean([r[key][k] for r in rows])), 6) for k in rows[0][key]}


def run(data_dir):
    cases, durations, eligibility, coverage = load_duration_cases(data_dir)
    x = np.asarray([case[2] for case in cases], dtype=object)
    if x.ndim != 2 or x.shape[1] != GEO_FIRST_COLUMN + len(GEO_NAMES):
        raise ValueError('Unexpected feature schema')
    folds = []
    previous = None
    for month in MONTHS:
        train, valid, start, cutoff, _ = indices(cases, month, 'expanding')
        if min(len(train), len(valid)) < 100:
            raise ValueError('Insufficient fold rows')
        if any(cases[i][0] >= cutoff or cases[i][1] >= start for i in train):
            raise ValueError('Training maturity guard failed')
        train_frame, cats = boosted_frame(x[train])
        val_frame, cats_val = boosted_frame(x[valid])
        if cats != cats_val or list(train_frame.columns) != list(val_frame.columns):
            raise ValueError('Feature schema changed')
        estimates = {}
        for quantile in QUANTILES:
            estimator = boosted_estimator(cats, quantile)
            estimator.fit(train_frame, durations[train])
            estimates[quantile] = np.maximum(0., estimator.predict(val_frame))
        stacked = np.sort(np.stack([estimates[q] for q in QUANTILES], axis=1), axis=1)
        low, median, high = stacked.T
        y = durations[valid]
        record = {
            'month': month,
            'train_rows': len(train),
            'validation_rows': len(valid),
            'training_purchase_cutoff_exclusive': cutoff.isoformat(),
            'training_delivery_known_before_exclusive': start.isoformat(),
            'raw_interval': interval_metrics(y, low, high),
            'raw_quantile_crossing_count': int(np.count_nonzero(
                (estimates[.1] > estimates[.5]) | (estimates[.5] > estimates[.9]))),
            'calibration': None,
            'calibrated_interval': None,
        }
        if previous is not None:
            matured = matured_previous_indices(cases, previous['validation_indices'], start)
            positions = np.asarray([previous['positions'][int(i)] for i in matured], dtype=int)
            if len(matured) < MIN_CALIBRATION:
                raise ValueError('Too few matured previous-month calibration cases')
            if any(cases[i][0] >= start or cases[i][1] >= start for i in matured):
                raise ValueError('Calibration time guard failed')
            radius = conformal_radius(durations[matured], previous['low'][positions],
                                      previous['high'][positions])
            if not np.isfinite(radius):
                raise ValueError('Calibration radius unavailable')
            clow, chigh = calibrate(low, high, radius)
            record['calibration'] = {
                'source_month': previous['month'],
                'source_validation_rows': len(previous['validation_indices']),
                'matured_calibration_rows': len(matured),
                'excluded_outcomes_not_known_at_start': len(previous['validation_indices']) - len(matured),
                'observed_outcome_cutoff_exclusive': start.isoformat(),
                'conformal_expansion_radius_days': round(radius, 6),
                'caveat': 'Maturity-filtered previous-month outcomes induce selection; no exchangeability or 80% guarantee.',
            }
            record['calibrated_interval'] = interval_metrics(y, clow, chigh)
        folds.append(record)
        previous = {'month': month, 'validation_indices': valid,
                    'positions': {int(i): k for k, i in enumerate(valid)},
                    'low': low.copy(), 'high': high.copy()}
    comparable = [f for f in folds if f['calibrated_interval'] is not None]
    return {
        'status': 'OLIST_V3_PREQUENTIAL_INTERVAL_CALIBRATION_DEVELOPMENT',
        'months': list(MONTHS), 'history': 'expanding', 'gap_days': PURCHASE_GAP_DAYS,
        'features': VARIANT, 'quantiles': list(QUANTILES), 'hgb_settings': HGB_PARAMETERS,
        'calibration_method': 'Previous-month out-of-fold split-conformal symmetric nonnegative score expansion',
        'nominal_interval_coverage': 1 - ALPHA,
        'minimum_matured_calibration_rows': MIN_CALIBRATION,
        'warmup_month': MONTHS[0],
        'unweighted_mean_on_eight_comparable_months': {
            'raw_interval': mean_of(comparable, 'raw_interval'),
            'calibrated_interval': mean_of(comparable, 'calibrated_interval'),
        },
        'eligibility': dict(sorted(eligibility.items())),
        'geographic_coverage': coverage,
        'folds': folds,
        'limitations': [
            'Repeatedly examined development months, not an untouched holdout.',
            'Previous-month out-of-fold calibration outcomes must be delivered by target month start.',
            'Maturity filtering excludes slowly delivered records, biasing the calibration sample.',
            'Temporal shift and outcome-dependent selection invalidate distribution-free coverage guarantees.',
            'Delivered-only retrospective selection; cannot infer coverage for all placed orders.',
            'Purchase-time provenance of cart, seller, promise, and geography has not been confirmed.',
            'Uses no June-August 2018 outcomes, saved model files, MLflow writes, or promotion.',
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('local_data/olist_raw'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    try:
        if args.output.exists():
            raise ValueError('Refusing to overwrite existing report')
        result = run(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
            f.write('\n')
        print(json.dumps({'status': result['status'],
                          'unweighted_mean_on_eight_comparable_months': result['unweighted_mean_on_eight_comparable_months'],
                          'calibration_by_month': [{
                              'month': z['month'],
                              'matured_rows': z['calibration']['matured_calibration_rows'] if z['calibration'] else None,
                              'radius_days': z['calibration']['conformal_expansion_radius_days'] if z['calibration'] else None,
                              'raw_coverage': z['raw_interval']['coverage'],
                              'calibrated_coverage': z['calibrated_interval']['coverage'] if z['calibrated_interval'] else None,
                          } for z in result['folds']], 'output': str(args.output)}, indent=2))
    except (ValueError, OSError, TypeError, KeyError, csv.Error) as err:
        p.exit(1, 'Interval calibration study refused: '+str(err)+'\n')


if __name__ == '__main__':
    main()
