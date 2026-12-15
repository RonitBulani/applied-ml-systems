"""Read-only, identifier-based historical Olist replay for the local demo."""

from functools import lru_cache
import math
from pathlib import Path
from threading import Lock

import numpy as np
from threadpoolctl import threadpool_limits

from compare_olist_promise_features import load_cases, make_model
from evaluate_olist_alert_budgets import top_budget
from evaluate_olist_windows import evaluate, fold_indices
from ml_common.classification import fit_predict_binary
from ml_common.integrity import sha256_file
from train_olist_baseline import load_cases as original_cases

SOURCE_SHA256 = {
    "olist_customers_dataset.csv": "983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2",
    "olist_orders_dataset.csv": "8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf",
    "olist_order_items_dataset.csv": "0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279",
}
MODEL = "purchase_time_plus_promise_provisional"
# Fixed aggregate references for the chosen variant, from the historical replay.
# (training rows, validation rows, positives, AP, AUC, Brier, 10% slots, hits)
REFERENCE = {
    '2017-09': (16221, 4150, 182, 0.12851, 0.703322, 0.04187, 415, 57),
    '2017-11': (24523, 7288, 904, 0.157261, 0.588108, 0.113189, 729, 133),
    '2018-01': (33421, 7069, 403, 0.098458, 0.617282, 0.053753, 707, 76),
    '2018-03': (46728, 7003, 1328, 0.316391, 0.646065, 0.169692, 701, 302),
    '2018-05': (60934, 6749, 443, 0.128054, 0.679374, 0.061341, 675, 122),
}


class UnsupportedOrder(ValueError):
    """An eligible historical order is outside the verified validation months."""


class OlistLookup:
    def __init__(self, base, cases):
        if len(base) != len(cases) or any(
            a[0] != b[0] or a[2] != b[2][:4] or a[3] != b[3] for a, b in zip(base, cases)
        ):
            raise ValueError("Historical order identities and feature rows disagree")
        self.base = base
        self.cases = cases
        self.index = {a[1]: i for i, a in enumerate(base)}
        if len(self.index) != len(base):
            raise ValueError("Duplicate order identities")
        self.x = np.asarray([r[2] for r in cases], dtype=object)
        self.y = np.asarray([r[3] for r in cases], dtype=int)
        self.lock = Lock()
        self.cache = {}

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        for name, expected in SOURCE_SHA256.items():
            if sha256_file(folder / name) != expected:
                raise ValueError("Historical Olist archive checksum mismatch")
        base, _ = original_cases(folder)
        cases, counts = load_cases(folder)
        if counts["eligible"] != 96470:
            raise ValueError("Unexpected historical order population")
        return cls(base, cases)

    def _month(self, month):
        if month not in REFERENCE:
            raise UnsupportedOrder("Order is outside the five evaluated purchase months")
        with self.lock:
            if month in self.cache:
                return self.cache[month]
            train, valid = fold_indices(self.cases, month)
            expected = REFERENCE[month]
            actual = self.y[valid]
            if (len(train), len(valid), int(actual.sum())) != expected[:3]:
                raise ValueError("Historical fold counts differ")
            with threadpool_limits(limits=1):
                p = fit_predict_binary(make_model(MODEL), self.x[train], self.y[train], self.x[valid])
            scores = evaluate(actual, p)
            if any(abs(scores[key] - reference) > 1.0000001e-6
                   for key, reference in zip(("average_precision", "roc_auc", "brier_score"), expected[3:6])):
                raise ValueError("Historical fold scores differ from reference")
            budget = top_budget(actual, p, .10)
            if (budget["selected_rows"], budget["late_in_selected"]) != expected[6:]:
                raise ValueError("Historical review capacity results differ")
            ranking = np.argsort(-p, kind="stable")
            ranks = np.empty(len(valid), dtype=int)
            ranks[ranking] = np.arange(1, len(valid)+1)
            result = (valid, {idx: pos for pos, idx in enumerate(valid)}, p, ranks,
                      int(math.ceil(len(valid) * .10)))
            self.cache[month] = result
            return result

    def predict(self, order_id):
        if order_id not in self.index:
            raise KeyError("Order not found in the eligible historical delivered cohort")
        idx = self.index[order_id]
        purchase, _, cols, late = self.base[idx]
        month = purchase.strftime("%Y-%m")
        valid, positions, p, ranks, capacity = self._month(month)
        if idx not in positions:
            raise UnsupportedOrder("Order is outside the verified validation cohort")
        pos = positions[idx]
        rank = int(ranks[pos])
        return {
            "order_id": order_id, "purchase_month": month,
            "customer_state": cols[0], "promise_days": int(self.cases[idx][2][-1]),
            "probability_late": float(p[pos]), "review_rank": rank,
            "review_slots": capacity, "cohort_size": len(valid), "flagged_for_review": rank <= capacity,
            "observed_late": bool(late),
            "scope": "Retrospective prediction for an eventually delivered historical order. "
                     "The score is not operationally calibrated; the flag uses the historical top-10% review budget.",
        }

    def example(self, position="high"):
        valid, _, _, ranks, _ = self._month("2018-05")
        target = {"high": 1, "middle": (len(valid) + 1) // 2, "low": len(valid)}.get(position)
        if target is None:
            raise ValueError("Unknown example position")
        idx = valid[int(np.flatnonzero(ranks == target)[0])]
        return {"order_id": self.base[idx][1]}


@lru_cache(maxsize=1)
def load_lookup(folder):
    return OlistLookup.load(folder)
