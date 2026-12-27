from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

from .constants import (
    ACD_INTERMEDIATE_UPPER,
    ACD_SHALLOW_UPPER,
    CALIBRATION_INTERCEPT,
    CALIBRATION_SLOPE,
    HIGH_RISK_CUTOFF,
    LOW_RISK_CUTOFF,
    QUADRANTS,
)


def eye_closure_score(quadrant_probs: np.ndarray) -> np.ndarray:
    """Eye-level multi-quadrant closure score s in [0, 4]: sum of closed-class probabilities."""
    return np.asarray(quadrant_probs, dtype=np.float64)[..., 2].sum(axis=-1)


def any_closure_score(quadrant_probs: np.ndarray) -> np.ndarray:
    """Eye-level any-quadrant closure score: max closed-class probability across quadrants."""
    return np.asarray(quadrant_probs, dtype=np.float64)[..., 2].max(axis=-1)


def fit_logistic_calibration(scores: np.ndarray, y_binary: np.ndarray) -> tuple[float, float]:
    """Fit logistic calibration on log(max(s, 1e-6)) using unpenalized logistic regression."""
    x = np.log(np.clip(np.asarray(scores, dtype=np.float64), 1e-6, None)).reshape(-1, 1)
    y = np.asarray(y_binary, dtype=np.int64)
    clf = LogisticRegression(C=1e12, solver="lbfgs", max_iter=1000)
    clf.fit(x, y)
    return float(clf.intercept_[0]), float(clf.coef_[0, 0])


def apply_logistic_calibration(
    scores: np.ndarray | float,
    intercept: float = CALIBRATION_INTERCEPT,
    slope: float = CALIBRATION_SLOPE,
) -> np.ndarray:
    x = np.log(np.clip(np.asarray(scores, dtype=np.float64), 1e-6, None))
    logits = intercept + slope * x
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def classify_risk(
    probability: float,
    low_cutoff: float = LOW_RISK_CUTOFF,
    high_cutoff: float = HIGH_RISK_CUTOFF,
) -> str:
    if probability < low_cutoff:
        return "low"
    if probability < high_cutoff:
        return "intermediate"
    return "high"


def classify_acd_band(acd_mm: float) -> str:
    if acd_mm < ACD_SHALLOW_UPPER:
        return "shallow"
    if acd_mm <= ACD_INTERMEDIATE_UPPER:
        return "intermediate"
    return "deeper"


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def compute_angle_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    calibrated_probs: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute quadrant-level and eye-level angle-closure metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = probs.argmax(axis=-1)

    flat_true = y_true.reshape(-1)
    flat_pred = y_pred.reshape(-1)
    s_multi = eye_closure_score(probs)
    s_any = any_closure_score(probs)
    y_multi = (y_true == 2).sum(axis=1) >= 2
    y_any = (y_true == 2).sum(axis=1) >= 1

    out: dict[str, float] = {
        "quadrant_macro_f1": float(f1_score(flat_true, flat_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "quadrant_accuracy": float(accuracy_score(flat_true, flat_pred)),
        "multi_quadrant_auroc": float(roc_auc_score(y_multi, s_multi)) if len(np.unique(y_multi)) > 1 else 0.0,
        "multi_quadrant_ap": float(average_precision_score(y_multi, s_multi)) if len(np.unique(y_multi)) > 1 else 0.0,
        "any_closure_auroc": float(roc_auc_score(y_any, s_any)) if len(np.unique(y_any)) > 1 else 0.0,
    }

    if calibrated_probs is not None:
        cal = np.asarray(calibrated_probs, dtype=np.float64)
        out["brier_score"] = float(brier_score_loss(y_multi.astype(int), cal))
        out["ece_10bin"] = expected_calibration_error(y_multi.astype(int), cal, n_bins=10)

    for idx, q in enumerate(QUADRANTS):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        out[f"{q}_accuracy"] = float(accuracy_score(yt, yp))
        out[f"{q}_macro_f1"] = float(f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0))
        q_closed = (yt == 2).astype(int)
        if len(np.unique(q_closed)) > 1:
            out[f"{q}_closed_auroc"] = float(roc_auc_score(q_closed, probs[:, idx, 2]))
    return out


def compute_acd_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    diff = y_pred - y_true
    abs_err = np.abs(diff)
    pearson = float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 and np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12 else 0.0
    mean_err = float(diff.mean())
    sd_err = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "pearson_r": pearson,
        "mean_signed_error": mean_err,
        "loa_lower": mean_err - 1.96 * sd_err,
        "loa_upper": mean_err + 1.96 * sd_err,
        "within_0.20mm": float((abs_err <= 0.20).mean()),
        "within_0.30mm": float((abs_err <= 0.30).mean()),
        "within_0.50mm": float((abs_err <= 0.50).mean()),
    }
