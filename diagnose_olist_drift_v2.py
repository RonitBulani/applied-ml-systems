"""Versioned Olist drift diagnostics with correct within-cohort shares.

Retains v1 counts, late rates, and eligibility. Recalculates the "share" field
for cohort-specific state/promise groups using that cohort's eligible orders,
rather than all eligible orders. Never modifies the v1 script or report.
"""
import argparse
import json
from pathlib import Path

from diagnose_olist_drift import audit as audit_v1


def within_cohort_shares(groups, cohorts, *, expect_complete=False):
    """Correct split-prefixed groups: 'train|SP' -> count / train orders.

    When group filtering exists (state subgroups), sums may be under 1.
    When expected to be complete (promise bands), validate count totals.
    """
    counts = {cohort: 0 for cohort in cohorts}
    updated = {}
    for key, value in groups.items():
        if "|" not in key:
            raise ValueError(f"Missing cohort prefix: {key}")
        cohort, _ = key.split("|", 1)
        if cohort not in cohorts:
            raise ValueError(f"Unknown cohort: {cohort}")
        denominator = cohorts[cohort]["orders"]
        numerator = value["orders"]
        if denominator <= 0 or numerator < 0 or numerator > denominator:
            raise ValueError(f"Invalid group total: {key}")
        counts[cohort] += numerator
        updated[key] = {
            **value,
            "share": round(numerator / denominator, 6),
            "share_denominator": denominator,
        }
    if any(count > cohorts[k]["orders"] for k, count in counts.items()):
        raise ValueError("Groups collectively exceed cohort total")
    if expect_complete and any(count != cohorts[k]["orders"] for k, count in counts.items()):
        raise ValueError("Expected a complete distribution for every cohort")
    return updated, counts


def repair(report):
    """Produce v2 from a fresh v1 aggregate, without using a saved report."""
    if report.get("status") != "OLIST_TEMPORAL_DRIFT_AUDIT":
        raise ValueError("Input is not the original Olist drift audit")
    cohorts = report["cohorts"]
    state, state_counts = within_cohort_shares(
        report["customer_states_by_cohort"], cohorts, expect_complete=False
    )
    promises, promise_counts = within_cohort_shares(
        report["promise_bands_by_cohort"], cohorts, expect_complete=True
    )
    return {
        **report,
        "status": "OLIST_TEMPORAL_DRIFT_AUDIT_V2",
        "method_change": "Cohort-specific group share = group orders / eligible orders within same cohort",
        "customer_states_by_cohort": state,
        "promise_bands_by_cohort": promises,
        "cohort_distribution_coverage": {
            cohort: {
                "eligible_orders": data["orders"],
                "state_groups_reported_orders": state_counts[cohort],
                "state_groups_omitted_orders": data["orders"] - state_counts[cohort],
                "promise_band_orders": promise_counts[cohort],
            }
            for cohort, data in cohorts.items()
        },
        "share_semantics": {
            "customer_states_by_cohort": (
                "share is within cohort; only high-volume state groups are reported, "
                "so displayed state shares need not sum to 1"
            ),
            "promise_bands_by_cohort": (
                "share is within cohort; exhaustive bands should sum to 1 up to rounding"
            ),
            "cohorts_monthly_overall": (
                "shares in cohorts, monthly, customer_states_overall and "
                "estimated_delivery_promise_bands retain v1 all-eligible denominators"
            ),
        },
        "original_v1_preserved": True,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Refusing to overwrite existing report")
        result = repair(audit_v1(args.data_dir))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        print(json.dumps({
            "status": result["status"],
            "output": str(args.output),
            "cohort_distribution_coverage": result["cohort_distribution_coverage"],
            "example_train_promise_22_30_share": result["promise_bands_by_cohort"].get(
                "train|22-30", {}
            ).get("share"),
            "note": "Full aggregate report saved; v1 retained unchanged.",
        }, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.exit(1, f"Olist drift v2 refused: {exc}\n")


if __name__ == "__main__":
    main()
