"""Baseline credit-risk model."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_baseline_model() -> Pipeline:
    """Return a transparent logistic-regression baseline.

    The baseline uses raw financial, procurement, and supply-chain variables. It
    is intentionally simple so the improved method can be compared against a
    clear reference model.
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(use_invariant_features=False)),
            (
                "classifier",
                LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs"),
            ),
        ]
    )
