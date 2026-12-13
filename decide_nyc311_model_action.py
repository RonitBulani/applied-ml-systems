"""Evidence-gated NYC 311 model monitoring decision (development only).

Reads existing 2025 diagnostic reports. Never retrains, promotes, calibrates or
scores 2026. Thresholds are explicit illustrative monitoring policy, not fitted
decision boundaries or service-level guarantees.
"""
import argparse
import json
from pathlib import Path

POLICY = {
    "minimum_season_rows": 1000,
    "minimum_high_risk_subgroup_rows": 100,
    "material_high_risk_overprediction_pp": 10.0,
    "material_brier_worsening": 0.01,
    "material_ap_drop": 0.05,
}


def decide(seasonal, conditional, robustness):
    expected = {
        "seasonal": (seasonal, "NYC311_2025_SEASONAL_RELIABILITY_DIAGNOSTIC"),
        "conditional": (conditional, "NYC311_2025_CONDITIONAL_CALIBRATION_DIAGNOSTIC"),
        "robustness": (robustness, "NYC311_CONDITIONAL_CALIBRATION_ROBUSTNESS"),
    }
    for name, (report, status) in expected.items():
        if report.get("status") != status or report.get("test_2026_scored") is not False:
            raise ValueError("Invalid or test-contaminated " + name + " report")
    hashes = (seasonal.get("csv_sha256"), conditional.get("csv_sha256"),
              robustness.get("source_csv_sha256"))
    if not all(isinstance(x, str) and x for x in hashes) or len(set(hashes)) != 1:
        raise ValueError("Monitoring reports must come from the same dataset fingerprint")
    if seasonal.get("train_year") != 2024 or seasonal.get("validation_year") != 2025 or conditional.get("train_year") != 2024 or conditional.get("validation_year") != 2025 or robustness.get("validation_year") != 2025:
        raise ValueError("Unexpected training or validation years")
    if seasonal.get("model") != conditional.get("model") or seasonal.get("model") != "request_time_features":
        raise ValueError("Monitoring reports use incompatible models")
    periods = seasonal["by_season"]
    flags = []
    blockers = [
        "Only two selected 2025 development weeks are represented.",
        "Data is completed-case-only; no point-in-time outcomes or full-population evidence.",
        "The 2026 cohort has been examined previously and is not an untouched test.",
        "Feature provenance at request creation has not been fully established.",
    ]
    for month in ("2025-03", "2025-09"):
        if periods[month]["n"] < POLICY["minimum_season_rows"]:
            blockers.append(month + " has insufficient validation records")
    delta = seasonal["september_minus_march"]
    if delta["average_precision"] <= -POLICY["material_ap_drop"]:
        flags.append({"code": "AP_DECLINE", "detail": "Large development-window AP decrease"})
    if delta["brier"] >= POLICY["material_brier_worsening"]:
        flags.append({"code": "BRIER_WORSENING", "detail": "Large development-window Brier increase"})
    high = robustness.get("high_risk_subgroups", {})
    for category, months in high.items():
        for month in ("2025-03", "2025-09"):
            item = months.get(month, {})
            if (item.get("eligible") is True and
                    item.get("high_risk_n", 0) >= POLICY["minimum_high_risk_subgroup_rows"] and
                    item.get("predicted_above_observed_upper_95_pp") is not None and
                    item["predicted_above_observed_upper_95_pp"] >= POLICY["material_high_risk_overprediction_pp"]):
                flags.append({"code": "HIGH_RISK_OVERPREDICTION",
                              "category": category, "period": month,
                              "lower_bound_excess_pp": item["predicted_above_observed_upper_95_pp"]})
    # Policy chooses investigation, not retraining: retrospective reports alone
    # cannot establish matured, point-in-time deployment performance.
    action = "INVESTIGATE" if flags else "MONITOR_WITH_LIMITATIONS"
    return {
        "status": "NYC311_DEVELOPMENT_MONITORING_DECISION",
        "decision": action,
        "automatic_retraining_authorised": False,
        "deployment_or_promotion_authorised": False,
        "new_test_evaluation_performed": False,
        "source_csv_sha256": hashes[0],
        "policy": POLICY,
        "triggers": flags,
        "retraining_blockers": blockers,
        "recommended_next_action": (
            "Document subgroup failure and define a fresh point-in-time, outcome-mature evaluation before testing recalibration or retraining."
            if flags else
            "Continue monitoring; establish prospective, matured data before any deployment or retraining decision."
        ),
        "limitations": [
            "Illustrative policy constants have not been validated against operational costs.",
            "Subgroup Wilson bounds ignore temporal dependence, source selection and model-fit uncertainty.",
            "This is a development evidence review, not production monitoring or an automatic retraining trigger.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasonal", type=Path, required=True)
    parser.add_argument("--conditional", type=Path, required=True)
    parser.add_argument("--robustness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; refusing overwrite")
    reports = [json.loads(p.read_text(encoding="utf-8"))
               for p in (args.seasonal, args.conditional, args.robustness)]
    outcome = decide(*reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: outcome[k] for k in
                      ("status", "decision", "automatic_retraining_authorised",
                       "deployment_or_promotion_authorised", "triggers", "recommended_next_action")}, indent=2))


if __name__ == "__main__":
    main()
