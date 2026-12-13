"""Robustness review of existing 2025 NYC 311 conditional calibration report.

Reads aggregates only; no model refit, no new labels, no 2026 scoring.
Sensitivity changes the category grouping threshold upward from 300.
Wilson intervals quantify sampling uncertainty of observed high-risk event rates,
not the full uncertainty of a fitted model or time-dependent process.
"""
import argparse
import json
import math
from pathlib import Path

from diagnose_nyc311_conditional_calibration import decompose

SIZES = (300, 500, 1000)
PERIODS = ("2025-03", "2025-09")


def wilson(positives, n, z=1.95996398454):
    if not isinstance(n, int) or n <= 0 or not 0 <= positives <= n:
        raise ValueError("Invalid binomial counts")
    p = positives / n
    den = 1 + z*z/n
    centre = (p + z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [round(max(0, centre-half), 6), round(min(1, centre+half), 6)]


def _aggregate_for_threshold(periods, minimum):
    month_groups = {label: periods[label]["groups"] for label in PERIODS}
    names = set(month_groups["2025-03"]) | set(month_groups["2025-09"])
    kept = {key for key in names if key != "OTHER" and all(
        key in month_groups[period] and month_groups[period][key]["n"] >= minimum
        for period in PERIODS)}
    grouped = {}
    for period in PERIODS:
        totals = {}
        other_count = other_error = 0.0
        for name, summary in month_groups[period].items():
            n = summary["n"]
            error_sum = n * summary["signed_bias"]
            if name in kept:
                totals[name] = (n, error_sum)
            else:
                other_count += n
                other_error += error_sum
        if not other_count:
            raise ValueError("OTHER group unavailable for sensitivity analysis")
        totals["OTHER"] = (int(other_count), other_error)
        grouped[period] = totals
    return len(kept), decompose(grouped["2025-03"], grouped["2025-09"])


def review(report):
    if report.get("status") != "NYC311_2025_CONDITIONAL_CALIBRATION_DIAGNOSTIC" or report.get("test_2026_scored") is not False:
        raise ValueError("Expected completed 2025-only conditional calibration report")
    if report.get("minimum_per_season_group_rows") != 300:
        raise ValueError("Requires existing 300-row minimum grouping")
    periods = report["periods"]
    sensitivity = []
    for minimum in SIZES:
        n, decomposition = _aggregate_for_threshold(periods, minimum)
        sensitivity.append({
            "min_rows_per_period": minimum,
            "retained_complaint_types": n,
            "signed_bias_change": decomposition["march_to_september_signed_bias_change"],
            "complaint_mix_component": decomposition["complaint_mix_component"],
            "within_category_component": decomposition["within_category_component"],
        })
    original = report["signed_bias_decomposition"]
    first = sensitivity[0]
    if abs(first["signed_bias_change"]-original["march_to_september_signed_bias_change"]) > 0.000003:
        raise ValueError("Aggregation failed to reproduce original signed-bias change")
    candidates = {}
    for name in ("Elevator", "UNSANITARY CONDITION", "OTHER"):
        if not all(name in periods[period]["groups"] for period in PERIODS):
            continue
        records = {}
        for period in PERIODS:
            item = periods[period]["groups"][name]
            n = item["high_risk_n"]
            if n < 100 or item["high_risk_observed"] is None:
                records[period] = {"eligible": False, "high_risk_n": n}
                continue
            count = round(n * item["high_risk_observed"])
            interval = wilson(count, n)
            predicted = item["high_risk_predicted"]
            records[period] = {
                "eligible": True,
                "high_risk_n": n,
                "observed_rate": round(count/n, 6),
                "observed_wilson_95": interval,
                "mean_predicted_risk": predicted,
                "prediction_above_observed_pp": round(100*(predicted-count/n), 3),
                "predicted_above_observed_upper_95_pp": round(100*(predicted-interval[1]), 3),
            }
        candidates[name] = records
    return {
        "status": "NYC311_CONDITIONAL_CALIBRATION_ROBUSTNESS",
        "source_csv_sha256": report["csv_sha256"],
        "validation_year": 2025,
        "test_2026_scored": False,
        "minimum_group_sensitivity": sensitivity,
        "high_risk_subgroups": candidates,
        "limitations": [
            "Uses previously published rounded category aggregates, not fresh individual predictions.",
            "Wilson intervals quantify binomial uncertainty conditional on selected cases, not temporal dependence, model fitting uncertainty or selection bias.",
            "High-risk counts were reconstructed from rounded rates; the source report does not store positive counts separately.",
            "Group-threshold sensitivity is for signed bias only; ECE is nonlinear and not decomposed.",
            "OTHER already pools types below 300 per season, so thresholds below 300 cannot be assessed.",
            "All analysis reuses 2025 development data; no model, threshold or calibration parameters were changed.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; refusing overwrite")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    result = review(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "minimum_group_sensitivity": result["minimum_group_sensitivity"],
        "high_risk_subgroups": result["high_risk_subgroups"],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
