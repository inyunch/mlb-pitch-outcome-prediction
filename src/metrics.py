from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_recall_fscore_support

from .data import CLASSES


def summarize(y, proba) -> dict:
    pred = proba.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(5), zero_division=0)
    out = {"accuracy": accuracy_score(y, pred),
           "macro_f1": f1_score(y, pred, average="macro"),
           "log_loss": log_loss(y, np.clip(proba, 1e-7, 1), labels=range(5))}
    out.update({f"f1_{c}": v for c, v in zip(CLASSES, f)})
    out.update({f"recall_{c}": v for c, v in zip(CLASSES, r)})
    return out


def hierarchical(y, proba) -> dict:
    """Decompose the 5-way problem into take/swing, then within each branch."""
    take = np.isin(y, [0, 1])
    p_take = proba[:, :2].sum(1)
    pred = proba.argmax(1)
    swing_pred = np.argmax(proba[:, 2:], 1) + 2
    take_pred = np.argmax(proba[:, :2], 1)
    return {
        "swing_vs_take_acc": float(((p_take > 0.5) == take).mean()),
        "ball_vs_cs_acc_given_take": float((take_pred[take] == y[take]).mean()),
        "contact_acc_given_swing": float((swing_pred[~take] == y[~take]).mean()),
        "overall_acc": float((pred == y).mean()),
    }
