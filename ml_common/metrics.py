"""Dataset-independent binary classification probability scores.

Keep data selection, thresholds, and report schemas in each application.
Rounding follows the existing NYC 311 and Olist six-decimal convention.
"""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def probability_scores(y_true, probabilities, *, allow_single_class=False):
    """Common AP, ROC-AUC and Brier calculations; no threshold or model selection.

    NYC 311's existing single-class behavior is ROC-AUC=None; Olist raises
    on single-class inputs. Callers choose via allow_single_class.
    """
    labels = np.asarray(y_true)
    scores = np.asarray(probabilities)
    has_both_classes = len(set(labels)) == 2
    return {
        "average_precision": round(float(average_precision_score(labels, scores)), 6),
        "roc_auc": (round(float(roc_auc_score(labels, scores)), 6)
                    if has_both_classes else
                    None if allow_single_class else
                    round(float(roc_auc_score(labels, scores)), 6)),
        "brier_score": round(float(brier_score_loss(labels, scores)), 6),
    }
