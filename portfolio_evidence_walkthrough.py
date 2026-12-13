"""Read-only portfolio walkthrough of existing NYC 311 and Olist evidence.

No refits, downloads, MLflow mutations or new test scoring. Accepts only the
established local aggregate reports and checks their provenance/scope before
emitting one concise machine-readable demonstration receipt.
"""
import argparse
import json
from pathlib import Path

OLIST_MONTHS = ("2017-09", "2017-11", "2018-01", "2018-03", "2018-05")
MODEL_NAMES = ("purchase_time_location", "purchase_time_plus_promise_provisional",
               "purchase_time_cart_promise_provisional")


def make_receipt(nyc_seasonal, nyc_conditional, nyc_robustness, nyc_decision, olist):
    nyc_reports = (nyc_seasonal, nyc_conditional, nyc_robustness, nyc_decision)
    nyc_status = ("NYC311_2025_SEASONAL_RELIABILITY_DIAGNOSTIC",
                  "NYC311_2025_CONDITIONAL_CALIBRATION_DIAGNOSTIC",
                  "NYC311_CONDITIONAL_CALIBRATION_ROBUSTNESS",
                  "NYC311_DEVELOPMENT_MONITORING_DECISION")
    for report, expected in zip(nyc_reports, nyc_status):
        if report.get("status") != expected or report.get("test_2026_scored") is not False and expected != "NYC311_DEVELOPMENT_MONITORING_DECISION":
            raise ValueError("NYC evidence status/scope mismatch: " + expected)
    if nyc_decision.get("new_test_evaluation_performed") is not False:
        raise ValueError("NYC monitoring receipt claims a new test evaluation")
    hashes = (
        nyc_seasonal.get("csv_sha256"), nyc_conditional.get("csv_sha256"),
        nyc_robustness.get("source_csv_sha256"), nyc_decision.get("source_csv_sha256"))
    if any(not isinstance(x, str) or not x for x in hashes) or len(set(hashes)) != 1:
        raise ValueError("NYC dataset fingerprints disagree")
    if nyc_decision.get("automatic_retraining_authorised") is not False or nyc_decision.get("deployment_or_promotion_authorised") is not False:
        raise ValueError("NYC monitoring result must not authorise retraining/deployment")
    if nyc_decision.get("decision") not in ("INVESTIGATE", "MONITOR_WITH_LIMITATIONS"):
        raise ValueError("Unexpected NYC decision")
    if olist.get("status") != "OLIST_DEVELOPMENT_ALERT_BUDGET_AND_CALIBRATION":
        raise ValueError("Unexpected Olist report")
    if tuple(olist.get("validation_months", [])) != OLIST_MONTHS or olist.get("purchase_gap_days") != 45:
        raise ValueError("Olist fold policy differs from predeclared development setup")
    if olist.get("predeclared_alert_budgets") != [0.05, 0.1]:
        raise ValueError("Olist alert budgets changed")
    if len(olist.get("folds", [])) != 5 or [x.get("validation_month") for x in olist["folds"]] != list(OLIST_MONTHS):
        raise ValueError("Olist fold details differ")
    for fold in olist["folds"]:
        if fold.get("validation_rows", 0) <= 0 or fold.get("validation_late", 0) <= 0:
            raise ValueError("Olist fold counts invalid")
        if not all(m in fold.get("models", {}) for m in MODEL_NAMES):
            raise ValueError("Olist models missing from fold")
        for model_name in MODEL_NAMES:
            detail = fold["models"][model_name]
            top10 = detail["alert_budgets"]["top_10_percent"]
            if (top10["selected_rows"] > fold["validation_rows"] or
                    top10["late_in_selected"] > fold["validation_late"] or
                    top10["late_in_selected"] > top10["selected_rows"] or
                    not (0 <= top10["precision"] <= 1) or not (0 <= top10["recall"] <= 1)):
                raise ValueError("Olist top-10 counts out of bounds")
    means = olist["unweighted_fold_mean"]
    ranking = {}
    for name in MODEL_NAMES:
        m = means[name]
        ranking[name] = {
            "roc_auc": m["roc_auc"],
            "top10_precision": m["top_10_percent"]["precision"],
            "top10_recall": m["top_10_percent"]["recall"],
        }
    elevator = nyc_robustness["high_risk_subgroups"].get("Elevator", {})
    alerts = [t for t in nyc_decision.get("triggers", [])
              if t.get("code") == "HIGH_RISK_OVERPREDICTION"]
    if nyc_decision["decision"] == "INVESTIGATE" and not nyc_decision.get("triggers"):
        raise ValueError("INVESTIGATE decision needs at least one trigger")
    return {
        "status": "APPLIED_ML_SYSTEMS_DEVELOPMENT_WALKTHROUGH",
        "reproduced_from_existing_reports_only": True,
        "no_new_model_training_or_test_scoring": True,
        "nyc311": {
            "scope": "retrospective completed requests; 2025 development validation",
            "data_fingerprint": hashes[0],
            "monitoring_decision": nyc_decision["decision"],
            "automatic_retraining_authorised": False,
            "subgroup_alert_count": len(alerts),
            "elevator_high_risk": {
                season: {"n": elevator.get(season, {}).get("high_risk_n"),
                         "prediction_above_observed_pp": elevator.get(season, {}).get("prediction_above_observed_pp")}
                for season in ("2025-03", "2025-09")
            },
            "readiness": "local inference demonstration; not approved for live decisions",
        },
        "olist": {
            "scope": "eventually delivered orders; five historical development folds",
            "validation_months": list(OLIST_MONTHS),
            "top10_ranking_comparison": ranking,
            "research_candidate": "purchase_time_plus_promise_provisional",
            "readiness": "ranking research only; no operational inference service",
        },
        "limitations": [
            "Aggregate development summaries do not replace raw-data reproducibility or independent testing.",
            "Prediction-time source-value histories and all-incoming-event outcome maturity remain unproven.",
            "NYC 2026 and Olist June-August 2018 were previously examined, not untouched test sets.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("nyc-seasonal", "nyc-conditional", "nyc-robustness", "nyc-decision", "olist"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists; refusing to overwrite")
    inputs = [args.nyc_seasonal, args.nyc_conditional, args.nyc_robustness,
              args.nyc_decision, args.olist]
    receipt = make_receipt(*(json.loads(path.read_text(encoding="utf-8")) for path in inputs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"status": receipt["status"],
                      "nyc311_decision": receipt["nyc311"]["monitoring_decision"],
                      "olist_research_candidate": receipt["olist"]["research_candidate"],
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
