import unittest
from datetime import datetime, timedelta

import numpy as np

from evaluate_olist_duration_quantiles_v3 import (QUANTILES, HGB_PARAMETERS, average, boosted_estimator,
    continuous_days, point_metrics, quantile_metrics, ridge_estimator)


class DurationQuantileTests(unittest.TestCase):
    def test_duration_continuous(self):
        a=datetime(2018,1,1)
        self.assertEqual(continuous_days(a,a+timedelta(hours=36)),1.5)

    def test_negative_duration_refused(self):
        with self.assertRaises(ValueError):
            continuous_days(datetime(2018,1,2),datetime(2018,1,1))

    def test_fixed_quantile_contract(self):
        self.assertEqual(QUANTILES,(.1,.5,.9))
        self.assertEqual(HGB_PARAMETERS['random_state'],42)

    def test_baseline_perfect(self):
        r=point_metrics(np.array([3.,3.]),np.array([3.,3.]))
        self.assertEqual(r['mae_days'],0)

    def test_negative_predictions_refused(self):
        with self.assertRaises(ValueError):
            point_metrics(np.array([1.]),np.array([-1.]))

    def test_quantile_interval_coverage(self):
        r=quantile_metrics([1,2,3],[0,0,0],[2,2,2],[4,4,4])
        self.assertEqual(r['q10_q90_coverage'],1)
        self.assertEqual(r['q10_q90_mean_width_days'],4)

    def test_crossing_is_recorded_and_repaired(self):
        r=quantile_metrics([2],[3],[2],[1])
        self.assertEqual(r['q10_q90_crossing_before_rearrangement'],1)
        self.assertEqual(r['q10_q90_coverage'],1)

    def test_estimator_configuration(self):
        self.assertIsNotNone(ridge_estimator())
        m=boosted_estimator(['categorical_0','categorical_9'],.5)
        self.assertEqual(m.named_steps['regressor'].quantile,.5)

    def test_empty_aggregate_refused(self):
        with self.assertRaises(ValueError):
            average([])

    def test_unweighted_aggregate(self):
        self.assertEqual(average([{'a':1},{'a':3}]),{'a':2.})


if __name__=='__main__':
    unittest.main()
