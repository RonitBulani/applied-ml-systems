import copy
import unittest

from diagnose_olist_drift_v2 import repair, within_cohort_shares


class OlistDriftV2Tests(unittest.TestCase):
    def setUp(self):
        self.cohorts = {
            "train": {"orders": 10, "late": 2, "late_rate": 0.2, "share": 0.5},
            "validation": {"orders": 6, "late": 1, "late_rate": 0.166667, "share": 0.3},
            "test": {"orders": 4, "late": 1, "late_rate": 0.25, "share": 0.2},
        }

    def test_uses_within_cohort_denominators(self):
        groups = {
            "train|SP": {"orders": 7, "late": 1, "late_rate": 1 / 7, "share": 0.35},
            "validation|SP": {"orders": 3, "late": 0, "late_rate": 0, "share": 0.15},
            "test|SP": {"orders": 2, "late": 1, "late_rate": 0.5, "share": 0.1},
        }
        updated, counts = within_cohort_shares(groups, self.cohorts)
        self.assertEqual(updated["train|SP"]["share"], 0.7)
        self.assertEqual(updated["validation|SP"]["share"], 0.5)
        self.assertEqual(updated["test|SP"]["share"], 0.5)
        self.assertEqual(updated["train|SP"]["share_denominator"], 10)
        self.assertEqual(counts["train"], 7)

    def test_exhaustive_promise_bands(self):
        groups = {
            "train|00-07": {"orders": 4, "late": 0, "late_rate": 0, "share": 0.2},
            "train|08-14": {"orders": 6, "late": 2, "late_rate": 1 / 3, "share": 0.3},
            "validation|15-21": {"orders": 6, "late": 1, "late_rate": 1 / 6, "share": 0.3},
            "test|22-30": {"orders": 4, "late": 1, "late_rate": 0.25, "share": 0.2},
        }
        updated, counts = within_cohort_shares(
            groups, self.cohorts, expect_complete=True
        )
        self.assertEqual(counts, {"train": 10, "validation": 6, "test": 4})
        self.assertEqual(updated["train|08-14"]["share"], 0.6)

    def test_refuse_incomplete_exhaustive_distribution(self):
        with self.assertRaises(ValueError):
            within_cohort_shares(
                {"train|00-07": {"orders": 9, "late": 0}},
                self.cohorts,
                expect_complete=True,
            )

    def test_v1_report_is_unchanged(self):
        report = {
            "status": "OLIST_TEMPORAL_DRIFT_AUDIT",
            "cohorts": self.cohorts,
            "customer_states_by_cohort": {
                "train|SP": {"orders": 7, "late": 1, "share": 0.35}
            },
            "promise_bands_by_cohort": {
                "train|31+": {"orders": 10, "late": 2, "share": 0.5},
                "validation|31+": {"orders": 6, "late": 1, "share": 0.3},
                "test|00-07": {"orders": 4, "late": 1, "share": 0.2},
            },
            "monthly": {"2018-01": {"orders": 20, "share": 1}},
        }
        original = copy.deepcopy(report)
        repaired = repair(report)
        self.assertEqual(report, original)
        self.assertEqual(repaired["status"], "OLIST_TEMPORAL_DRIFT_AUDIT_V2")
        self.assertEqual(repaired["customer_states_by_cohort"]["train|SP"]["share"], 0.7)
        self.assertEqual(repaired["cohort_distribution_coverage"]["train"]["state_groups_omitted_orders"], 3)
        self.assertEqual(repaired["monthly"], report["monthly"])


if __name__ == "__main__":
    unittest.main()
