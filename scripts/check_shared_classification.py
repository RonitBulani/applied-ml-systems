"""Replay the known historical data with direct and shared classifier execution."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from threadpoolctl import threadpool_limits

from ml_common.classification import fit_predict_binary, positive_probabilities
from ml_common.integrity import sha256_file


# Aggregate references from the first AR-02 replay, with no individual predictions.
OLIST_SOURCES = {'olist_customers_dataset.csv': '983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2',
 'olist_order_items_dataset.csv': '0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279',
 'olist_orders_dataset.csv': '8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf'}
OLIST_REFERENCE = (
    ('2017-09', 'constant', 16221, 4150, 182, 0.043855, 0.5, 0.042019, 208, 7, 415, 12),
    ('2017-09', 'purchase_time_location', 16221, 4150, 182, 0.117215, 0.676894, 0.040786, 208, 31, 415, 47),
    ('2017-09', 'purchase_time_plus_promise_provisional', 16221, 4150, 182, 0.12851, 0.703322, 0.04187, 208, 34, 415, 57),
    ('2017-09', 'purchase_time_plus_cart_provisional', 16221, 4150, 182, 0.114243, 0.681217, 0.040805, 208, 35, 415, 49),
    ('2017-09', 'purchase_time_cart_promise_provisional', 16221, 4150, 182, 0.127477, 0.717535, 0.043826, 208, 31, 415, 60),
    ('2017-11', 'constant', 24523, 7288, 904, 0.12404, 0.5, 0.116454, 365, 11, 729, 25),
    ('2017-11', 'purchase_time_location', 24523, 7288, 904, 0.15364, 0.571033, 0.115743, 365, 61, 729, 114),
    ('2017-11', 'purchase_time_plus_promise_provisional', 24523, 7288, 904, 0.157261, 0.588108, 0.113189, 365, 64, 729, 133),
    ('2017-11', 'purchase_time_plus_cart_provisional', 24523, 7288, 904, 0.158685, 0.582305, 0.115451, 365, 63, 729, 123),
    ('2017-11', 'purchase_time_cart_promise_provisional', 24523, 7288, 904, 0.16729, 0.60474, 0.112401, 365, 70, 729, 141),
    ('2018-01', 'constant', 33421, 7069, 403, 0.057009, 0.5, 0.054137, 354, 9, 707, 24),
    ('2018-01', 'purchase_time_location', 33421, 7069, 403, 0.101516, 0.635735, 0.053762, 354, 38, 707, 64),
    ('2018-01', 'purchase_time_plus_promise_provisional', 33421, 7069, 403, 0.098458, 0.617282, 0.053753, 354, 39, 707, 76),
    ('2018-01', 'purchase_time_plus_cart_provisional', 33421, 7069, 403, 0.104708, 0.651369, 0.053656, 354, 36, 707, 70),
    ('2018-01', 'purchase_time_cart_promise_provisional', 33421, 7069, 403, 0.10324, 0.63104, 0.053973, 354, 50, 707, 79),
    ('2018-03', 'constant', 46728, 7003, 1328, 0.189633, 0.5, 0.172036, 351, 93, 701, 199),
    ('2018-03', 'purchase_time_location', 46728, 7003, 1328, 0.289933, 0.626455, 0.172022, 351, 119, 701, 236),
    ('2018-03', 'purchase_time_plus_promise_provisional', 46728, 7003, 1328, 0.316391, 0.646065, 0.169692, 351, 139, 701, 302),
    ('2018-03', 'purchase_time_plus_cart_provisional', 46728, 7003, 1328, 0.291411, 0.63944, 0.171179, 351, 125, 701, 248),
    ('2018-03', 'purchase_time_cart_promise_provisional', 46728, 7003, 1328, 0.327001, 0.665713, 0.168196, 351, 139, 701, 299),
    ('2018-05', 'constant', 60934, 6749, 443, 0.065639, 0.5, 0.061431, 338, 12, 675, 29),
    ('2018-05', 'purchase_time_location', 60934, 6749, 443, 0.083626, 0.578766, 0.062505, 338, 23, 675, 57),
    ('2018-05', 'purchase_time_plus_promise_provisional', 60934, 6749, 443, 0.128054, 0.679374, 0.061341, 338, 59, 675, 122),
    ('2018-05', 'purchase_time_plus_cart_provisional', 60934, 6749, 443, 0.087981, 0.594731, 0.062447, 338, 33, 675, 73),
    ('2018-05', 'purchase_time_cart_promise_provisional', 60934, 6749, 443, 0.134338, 0.703624, 0.061069, 338, 66, 675, 121),
)
NYC_SOURCE = "09974a5a7897c234a1ed764a8580453f52c9d08a7a5a78a488839e23ae28cba6"
NYC_COUNTS = {"2024-03": 58503, "2024-09": 67159, "2025-03": 63634,
              "2025-09": 66149, "2026-09": 68532}
NYC_REFERENCE = {
    3: (63634, 14561, 17351, 12610, .812150, .945659, .075378),
    9: (66149, 15639, 19331, 13931, .810054, .949552, .075843),
    0: (129783, 30200, 36682, 26541, .812142, .947876, .075615),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal_scores(actual, expected):
    return max(abs(a - b) for a, b in zip(actual, expected, strict=True)) <= 1.0000001e-6


def olist(folder):
    from compare_olist_promise_features import load_cases, make_model
    from evaluate_olist_windows import fold_indices, evaluate
    from evaluate_olist_alert_budgets import top_budget

    for name, expected in OLIST_SOURCES.items():
        require(sha256_file(folder / name) == expected, "Olist source checksum mismatch: " + name)
    cases, counts = load_cases(folder)
    require(counts["eligible"] == len(cases) == 96470, "Unexpected Olist population")
    x = np.asarray([r[2] for r in cases], dtype=object)
    y = np.asarray([r[3] for r in cases], dtype=int)
    for month, name, nfit, nvalid, late, ap, auc, brier, s5, h5, s10, h10 in OLIST_REFERENCE:
        train, valid = fold_indices(cases, month)
        require((len(train), len(valid), int(y[valid].sum())) == (nfit, nvalid, late),
                "Olist fold changed")
        direct = make_model(name).fit(x[train], y[train]).predict_proba(x[valid])[:, 1]
        shared = fit_predict_binary(make_model(name), x[train], y[train], x[valid])
        require(np.array_equal(direct, shared), f"Per-order probabilities differ: {month} {name}")
        metrics = evaluate(y[valid], shared)
        require(equal_scores([metrics[k] for k in ("average_precision", "roc_auc", "brier_score")],
                             [ap, auc, brier]), f"Archived score differs: {month} {name}")
        for fraction, selected, hits in ((.05, s5, h5), (.10, s10, h10)):
            budget = top_budget(y[valid], shared, fraction)
            require((budget["selected_rows"], budget["late_in_selected"]) == (selected, hits),
                    f"Archived budget differs: {month} {name} {fraction}")
        print(month, name, "MATCH")
    print("OLIST_SHARED_REPLAY_PASS | 25 model-months | 50 budgets | exact per-order probabilities")


def nyc(root):
    from train_nyc311_baseline import FEATURES, fit_model, make_model, metrics, prep, read_data
    from train_nyc311_multiseason import check_dates

    files = [root] if root.is_file() else sorted(root.rglob("closed_requests.csv"))
    source = next((p for p in files if p.is_file() and sha256_file(p) == NYC_SOURCE), None)
    require(source is not None, "Original NYC closed_requests.csv not found")
    folder = source.parent
    rows, labels, years, checksum = read_data(folder)
    require(checksum == NYC_SOURCE and check_dates(folder) == NYC_COUNTS, "Unexpected NYC cohort")
    train, valid = np.flatnonzero(years == 2024), np.flatnonzero(years == 2025)
    y, actual = labels[train], labels[valid]
    for name, fields in (("constant", ("complaint_type",)),
                         ("complaint_type_only", ("complaint_type",)),
                         ("request_time_features", FEATURES)):
        x = prep([rows[i] for i in train], fields)
        v = prep([rows[i] for i in valid], fields)
        direct = make_model(name, fields).fit(x, y).predict_proba(v)[:, 1]
        model = fit_model(name, x, y, fields)
        shared = positive_probabilities(model, v, feature_count=len(fields))
        require(np.array_equal(direct, shared), "Per-request probabilities differ: " + name)
        print(name, "MATCH")
    # The final variant above is the original six-field model at threshold .40.
    months = np.array([int(rows[i]["month"]) for i in valid])
    for month, ref in NYC_REFERENCE.items():
        mask = months == month if month else np.ones(len(valid), dtype=bool)
        result = metrics(actual[mask], shared[mask], .40)
        counts = (result["n"], result["positive"], result["tp"] + result["fp"], result["tp"])
        scores = [result[key] for key in ("average_precision_pr_auc", "roc_auc", "brier_score")]
        require(counts == ref[:4] and equal_scores(scores, ref[4:]), "Archived NYC result differs")
        print(month or "pooled", *counts, *scores, "MATCH")
    print("NYC_SHARED_REPLAY_PASS | 2026 not scored | exact per-request probabilities")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("olist", "nyc"))
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (olist if args.study == "olist" else nyc)(args.source)
