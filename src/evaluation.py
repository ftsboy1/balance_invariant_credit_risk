"""Evaluation metrics for credit-risk experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true: pd.Series | np.ndarray, risk_score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute discrimination, calibration, and threshold metrics."""
    pred = (risk_score >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, risk_score)),
        "average_precision": float(average_precision_score(y_true, risk_score)),
        "brier_score": float(brier_score_loss(y_true, risk_score)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
    }


def accounting_scale_stability(model, X: pd.DataFrame, random_state: int = 7) -> float:
    """Measure risk-score stability under joint accounting-scale changes.

    Lower values are better. A robust model should produce similar risk scores
    when revenue, cash, debt, assets, and liabilities are rescaled together.
    """
    rng = np.random.default_rng(random_state)
    X_scaled = X.copy()
    scale_cols = ["revenue", "cash", "debt", "assets", "liabilities"]
    scales = rng.lognormal(mean=0.0, sigma=0.6, size=len(X_scaled))
    for col in scale_cols:
        X_scaled[col] = X_scaled[col].to_numpy() * scales
    original = model.predict_proba(X)[:, 1]
    perturbed = model.predict_proba(X_scaled)[:, 1]
    return float(np.mean(np.abs(original - perturbed)))


def sector_risk_spread(X: pd.DataFrame, risk_score: np.ndarray) -> float:
    """Report spread in mean predicted risk across sectors.

    This is not a fairness proof. It is a diagnostic showing whether risk scores
    differ strongly across industry groups in the synthetic sample.
    """
    frame = X[["sector"]].copy()
    frame["risk_score"] = risk_score
    means = frame.groupby("sector")["risk_score"].mean()
    return float(means.max() - means.min())


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series | np.ndarray) -> dict[str, float]:
    """Evaluate a fitted model on standard and robustness metrics."""
    risk_score = model.predict_proba(X_test)[:, 1]
    metrics = classification_metrics(y_test, risk_score)
    metrics["scale_stability_mae"] = accounting_scale_stability(model, X_test)
    metrics["sector_risk_spread"] = sector_risk_spread(X_test, risk_score)
    return metrics
