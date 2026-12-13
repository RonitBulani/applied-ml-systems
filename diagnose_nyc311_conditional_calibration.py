"""NYC 311 2025 conditional calibration and complaint-mix decomposition.

The pre-specified 2024-fitted request-time model is scored on March and
September 2025 only. Diagnostic-only; no parameter, threshold or group tuning.
The decomposition applies to signed mean prediction error, NOT to nonlinear ECE.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from train_nyc311_baseline import FEATURES, fit_model, prep, read_data
from train_nyc311_multiseason import check_dates
from evaluate_nyc311_seasonal_reliability import calibration_bins

SEASONS = {"2025-03": 3, "2025-09": 9}
HIGH_RISK_LOWER = 0.9
MIN_GROUP_ROWS = 300
MIN_HIGH_RISK_ROWS = 100


def summarize(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or not len(y) or len(y) != len(p):
        raise ValueError("Invalid summary vectors")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid labels or probabilities")
    high = p >= HIGH_RISK_LOWER
    result = {
        "n": int(len(y)),
        "positive": int(y.sum()),
        "observed_rate": round(float(y.mean()), 6),
        "mean_predicted_risk": round(float(p.mean()), 6),
        "signed_bias": round(float((p - y).mean()), 6),
        "brier": round(float(np.mean((p-y)**2)), 6),
        "ece_equal_width": calibration_bins(y, p)["ece_equal_width"],
        "high_risk_n": int(high.sum()),
        "high_risk_predicted": round(float(p[high].mean()), 6) if high.sum() >= MIN_HIGH_RISK_ROWS else None,
        "high_risk_observed": round(float(y[high].mean()), 6) if high.sum() >= MIN_HIGH_RISK_ROWS else None,
    }
    return result


def decompose(march, september):
    """Exact symmetric two-factor decomposition of unrounded signed bias.

    Each mapping holds group -> (count, sum(predicted - actual)).
    All categories must be represented in each period, including OTHER.
    """
    keys = sorted(set(march) | set(september))
    nm = sum(march.get(k, (0, 0))[0] for k in keys)
    ns = sum(september.get(k, (0, 0))[0] for k in keys)
    if not nm or not ns:
        raise ValueError("Both seasonal totals must be positive")
    composition = within = 0.0
    contributions = []
    for key in keys:
        cm, em = march.get(key, (0, 0))
        cs, es = september.get(key, (0, 0))
        # Require nonempty cells for identified category effects.
        if not cm or not cs:
            raise ValueError("Group absent from one period; group sparse categories into OTHER")
        wm, ws = cm / nm, cs / ns
        bm, bs = em / cm, es / cs
        composition_part = (ws-wm)*(bs+bm)/2
        within_part = (bs-bm)*(ws+wm)/2
        composition += composition_part
        within += within_part
        contributions.append({
            "category": key, "march_share": round(wm, 6),
            "september_share": round(ws, 6),
            "march_signed_bias": round(bm, 6),
            "september_signed_bias": round(bs, 6),
            "composition_component": round(composition_part, 6),
            "within_component": round(within_part, 6),
        })
    delta = (sum(s for _, s in september.values()) / ns -
             sum(s for _, s in march.values()) / nm)
    if abs(delta - composition - within) > 1e-10:
        raise ValueError("Composition decomposition failed to reconcile")
    return {
        "march_to_september_signed_bias_change": round(delta, 6),
        "complaint_mix_component": round(composition, 6),
        "within_category_component": round(within, 6),
        "sum_components": round(composition + within, 6),
        "group_contributions": contributions,
    }


def diagnose(rows, labels, years, predictions, min_group_rows=MIN_GROUP_ROWS):
    """Use existing validation predictions; no fitting or model selection here."""
    val = np.flatnonzero(np.asarray(years) == 2025)
    if len(val) != len(predictions):
        raise ValueError("2025 predictions must match validation rows")
    y = np.asarray(labels)[val]
    p = np.asarray(predictions, dtype=float)
    months = np.asarray([int(rows[i]["month"]) for i in val])
    category = np.asarray([rows[i]["complaint_type"] for i in val], dtype=str)
    counts = {month: Counter(category[months == month]) for month in SEASONS.values()}
    eligible = {k for k in counts[3].keys() & counts[9].keys()
                if min(counts[3][k], counts[9][k]) >= min_group_rows}
    # Fixed pooled grouping for both periods: all sparse / new types in OTHER.
    group = np.asarray([c if c in eligible else "OTHER" for c in category])
    unique = sorted(set(group))
    per_period = {}
    decomposable = {}
    for label, month in SEASONS.items():
        mask = months == month
        if int(mask.sum()) < 100 or len(np.unique(y[mask])) != 2:
            raise ValueError("Insufficient 2025 seasonal observations")
        per_period[label] = {
            "overall": summarize(y[mask], p[mask]),
            "groups": {},
        }
        totals = {}
        for name in unique:
            part = mask & (group == name)
            if not part.any():
                raise ValueError("Shared category grouping has an empty cell")
            per_period[label]["groups"][name] = summarize(y[part], p[part])
            totals[name] = (int(part.sum()), float((p[part]-y[part]).sum()))
        decomposable[label] = totals
    decomposition = decompose(decomposable["2025-03"], decomposable["2025-09"])
    return {
        "status": "NYC311_2025_CONDITIONAL_CALIBRATION_DIAGNOSTIC",
        "threshold_for_reporting": 0.9,
        "minimum_per_season_group_rows": min_group_rows,
        "group_count_excluding_other": len(eligible),
        "test_2026_scored": False,
        "periods": per_period,
        "signed_bias_decomposition": decomposition,
        "limitations": [
            "This is a descriptive analysis of reused 2025 development data, not a new holdout.",
            "High-risk estimates are omitted for categories with fewer than 100 high-risk cases.",
            "OTHER pools sparse categories and may mask important subgroup behaviour.",
            "Symmetric decomposition separates signed mean bias only, not ECE or causal effects.",
            "Category shares and within-category changes are associative, not causal.",
            "Closed-only selection and request-time feature provenance are unresolved.",
            "One week each in March and September cannot establish year-round drift.",
        ],
    }


def evaluate(folder, min_group_rows=MIN_GROUP_ROWS):
    if not isinstance(min_group_rows, int) or min_group_rows < 1:
        raise ValueError("Minimum group count must be a positive integer")
    folder = Path(folder)
    rows, labels, years, fingerprint = read_data(folder)
    check_dates(folder)
    train = np.flatnonzero(years == 2024)
    validation = np.flatnonzero(years == 2025)
    if len(train) < 100 or len(np.unique(labels[train])) < 2:
        raise ValueError("Insufficient 2024 training observations")
    model = fit_model("request_time_features",
                      prep([rows[i] for i in train], FEATURES), labels[train], FEATURES)
    probabilities = model.predict_proba(prep([rows[i] for i in validation], FEATURES))[:, 1]
    result = diagnose(rows, labels, years, probabilities, min_group_rows)
    result.update({
        "csv_sha256": fingerprint,
        "model": "request_time_features",
        "train_year": 2024,
        "validation_year": 2025,
        "test_2026_scored": False,
        "model_updated": False,
        "classification_threshold_updated": False,
    })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; refusing to overwrite")
    result = evaluate(args.dataset_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary = {
        "status": result["status"], "test_2026_scored": False,
        "group_count_excluding_other": result["group_count_excluding_other"],
        "signed_bias_decomposition": {
            k: v for k, v in result["signed_bias_decomposition"].items()
            if k != "group_contributions"},
        "report_path": str(args.output),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
