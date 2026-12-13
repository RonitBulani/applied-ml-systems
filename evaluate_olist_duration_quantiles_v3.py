"""Read-only Olist delivered-only duration modelling on nine development months.

No future delivery outcomes enter model fitting, and no June-August 2018 validation.
The labels and cart/promise/geographic features are retrospective/provisional.
No model, MLflow, or customer-facing probability output is persisted.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from audit_olist import parse_date
from compare_olist_catboost_geo_v3 import build_native_frame
from evaluate_olist_geo_ablation_v3 import feature_columns
from evaluate_olist_rolling_origin_v3 import MONTHS, indices
from evaluate_olist_windows import PURCHASE_GAP_DAYS
from olist_geo_model_features_v3 import GEO_FIRST_COLUMN, GEO_NAMES, load_geo_cases
from train_olist_baseline import load_cases as load_original_cases

VARIANT = 'plus_seller_distance_interaction'
QUANTILES = (0.1, 0.5, 0.9)
SEED = 42
HGB_PARAMETERS = {'max_iter': 100, 'max_leaf_nodes': 15, 'learning_rate': 0.05,
                  'l2_regularization': 10.0, 'min_samples_leaf': 40,
                  'max_bins': 128, 'random_state': SEED}


def continuous_days(purchase, delivered):
    """Duration from purchase to delivery; reject negative or invalid values."""
    if purchase is None or delivered is None or delivered < purchase:
        raise ValueError('Invalid purchase/delivery timestamp')
    days = (delivered - purchase).total_seconds() / 86400.0
    if not math.isfinite(days) or days < 0:
        raise ValueError('Invalid delivery duration')
    return days


def load_duration_cases(folder):
    """Align existing guarded purchase-time feature cases with order-level dates."""
    folder = Path(folder)
    cases, eligibility, coverage = load_geo_cases(folder)
    original, other_eligibility = load_original_cases(folder)
    if len(original) != len(cases) or eligibility != other_eligibility:
        raise ValueError('Feature case/identity alignment count mismatch')
    path = folder / 'olist_orders_dataset.csv'
    order_times = {}
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        required = {'order_id','order_purchase_timestamp','order_delivered_customer_date'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Missing order timestamp fields')
        for row in reader:
            order_id = row['order_id']
            if not order_id or order_id in order_times:
                raise ValueError('Duplicate or missing order id')
            order_times[order_id] = (parse_date(row['order_purchase_timestamp']),
                                     parse_date(row['order_delivered_customer_date']))
    durations = []
    for (old_purchase, order_id, old_features, old_late), (purchase, delivery, features, late) in zip(original, cases):
        if old_purchase != purchase or old_late != late or tuple(features[:4]) != tuple(old_features):
            raise ValueError('Case alignment mismatch')
        if order_id not in order_times or order_times[order_id] != (purchase, delivery):
            raise ValueError('Order date/identity alignment mismatch')
        durations.append(continuous_days(purchase, delivery))
    return cases, np.asarray(durations, dtype=float), eligibility, coverage


def ridge_estimator():
    cats, nums = feature_columns(VARIANT)
    return Pipeline([
        ('features', ColumnTransformer([
            ('categorical', OneHotEncoder(handle_unknown='ignore'), cats),
            ('numeric', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                                  ('scale', StandardScaler())]), nums),
        ])),
        ('regressor', Ridge(alpha=20.0, solver='lsqr')),
    ])


def boosted_frame(x):
    """Raw categories/numerics. Fit categorical encodings exclusively on training."""
    frame, categorical_names = build_native_frame(x, VARIANT)
    # A dataframe is used only to keep one-to-one columns and names.
    return frame, categorical_names


def boosted_estimator(categorical_names, quantile):
    cats, nums = feature_columns(VARIANT)
    numeric_names = [f'numeric_{i}' for i in nums]
    transform = ColumnTransformer([
        ('categorical', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1,
                                       encoded_missing_value=-1), categorical_names),
        ('numeric', SimpleImputer(strategy='median', keep_empty_features=True), numeric_names),
    ], sparse_threshold=0)
    categorical_flags = [True] * len(cats) + [False] * len(nums)
    regressor = HistGradientBoostingRegressor(loss='quantile', quantile=quantile,
                                               categorical_features=categorical_flags,
                                               **HGB_PARAMETERS)
    return Pipeline([('features', transform), ('regressor', regressor)])


def point_metrics(y, prediction):
    values = np.asarray(prediction, dtype=float)
    if len(y) != len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid positive duration predictions')
    return {'mae_days': round(float(mean_absolute_error(y, values)), 6),
            'rmse_days': round(float(np.sqrt(mean_squared_error(y, values))), 6),
            'median_ae_days': round(float(np.median(np.abs(y - values))), 6),
            'bias_days': round(float(np.mean(values - y)), 6)}


def quantile_metrics(y, low, median, high):
    y = np.asarray(y, dtype=float)
    low, median, high = (np.maximum(0., np.asarray(z, dtype=float)) for z in (low, median, high))
    if any(len(v) != len(y) or not np.isfinite(v).all() for v in (low, median, high)):
        raise ValueError('Invalid quantile predictions')
    crossing = int(np.count_nonzero((low > median) | (median > high)))
    # Monotone rearrangement avoids producing inverted end-user intervals.
    low, median, high = np.sort(np.stack((low, median, high), axis=1), axis=1).T
    return {'q10_pinball_days': round(float(mean_pinball_loss(y, low, alpha=0.1)), 6),
            'q50_pinball_days': round(float(mean_pinball_loss(y, median, alpha=0.5)), 6),
            'q90_pinball_days': round(float(mean_pinball_loss(y, high, alpha=0.9)), 6),
            'q10_q90_coverage': round(float(np.mean((y >= low) & (y <= high))), 6),
            'q10_q90_mean_width_days': round(float(np.mean(high - low)), 6),
            'q10_q90_crossing_before_rearrangement': crossing,
            'median_point': point_metrics(y, median)}


def average(rows):
    if not rows:
        raise ValueError('No fold scores')
    return {key: round(float(np.mean([row[key] for row in rows])), 6) for key in rows[0]}


def run(data_dir):
    cases, duration, eligibility, coverage = load_duration_cases(data_dir)
    x = np.asarray([case[2] for case in cases], dtype=object)
    if x.ndim != 2 or x.shape[1] != GEO_FIRST_COLUMN + len(GEO_NAMES) or len(duration) != len(cases):
        raise ValueError('Unexpected feature or duration schema')
    folds = []
    for month in MONTHS:
        train, valid, start, cutoff, _ = indices(cases, month, 'expanding')
        if min(len(train), len(valid)) < 100 or any(cases[i][0] >= cutoff or cases[i][1] >= start for i in train):
            raise ValueError('Insufficient or immature training data for '+month)
        target_train, target_valid = duration[train], duration[valid]
        baseline = float(np.median(target_train))
        baseline_pred = np.full(len(valid), baseline)
        ridge = ridge_estimator()
        ridge.fit(x[train], np.log1p(target_train))
        ridge_pred = np.maximum(0., np.expm1(ridge.predict(x[valid])))
        train_frame, cats = boosted_frame(x[train])
        valid_frame, valid_cats = boosted_frame(x[valid])
        if cats != valid_cats or list(train_frame.columns) != list(valid_frame.columns):
            raise ValueError('Boosted frame mismatch')
        q = {}
        for alpha in QUANTILES:
            model = boosted_estimator(cats, alpha)
            model.fit(train_frame, target_train)
            q[alpha] = model.predict(valid_frame)
        folds.append({'month':month, 'train_rows':len(train), 'validation_rows':len(valid),
                      'training_purchase_cutoff_exclusive':cutoff.isoformat(),
                      'training_deliveries_known_before_exclusive':start.isoformat(),
                      'historical_median_days':round(baseline,6),
                      'historical_median':point_metrics(target_valid, baseline_pred),
                      'ridge_log_duration':point_metrics(target_valid, ridge_pred),
                      'quantile_boosting':quantile_metrics(target_valid,q[0.1],q[0.5],q[0.9])})
    summary = {'historical_median':average([f['historical_median'] for f in folds]),
               'ridge_log_duration':average([f['ridge_log_duration'] for f in folds]),
               'quantile_median':average([f['quantile_boosting']['median_point'] for f in folds]),
               'quantile_interval':average([{k:v for k,v in f['quantile_boosting'].items() if k not in ('median_point','q10_q90_crossing_before_rearrangement')} for f in folds])}
    return {'status':'OLIST_V3_DELIVERED_DURATION_QUANTILE_DEVELOPMENT',
            'months':list(MONTHS), 'history':'expanding','gap_days':PURCHASE_GAP_DAYS,
            'features':VARIANT, 'quantiles':list(QUANTILES),
            'hgb_settings':HGB_PARAMETERS,'ridge_alpha':20.,'eligibility':dict(sorted(eligibility.items())),
            'geographic_coverage':coverage,'unweighted_month_mean':summary,'folds':folds,
            'limitations':['Development-only months examined before; not independent confirmation.',
                           'Retrospectively delivered orders only; selection and outcome-maturity bias.',
                           'Features including seller assignment, ZIP centroid and promise have unverified purchase-time provenance.',
                           'Quantile intervals are not calibrated prediction intervals for all orders.',
                           'Calendar-day lateness is not equivalent to fractional-duration thresholding.',
                           'No June-August 2018 outcome inspection, MLflow writes or model promotion.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('local_data/olist_raw'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError('Refusing overwrite')
        report=run(args.data_dir)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8') as f:
            json.dump(report,f,indent=2)
            f.write('\n')
        print(json.dumps({'status':report['status'],'unweighted_month_mean':report['unweighted_month_mean'],
                          'output':str(args.output)},indent=2))
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as e:
        parser.exit(1,'Duration quantile comparison refused: '+str(e)+'\n')


if __name__=='__main__':
    main()
