"""Improved symmetry-aware credit-risk model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import add_balance_invariant_features, build_preprocessor


class SymmetryAwareCreditRiskModel:
    """Scale-invariant credit-risk model with engineered balance features.

    The model combines three ideas:
    1. Financial ratio features that should be invariant to balance-sheet scale.
    2. Counterfactual training examples created by jointly rescaling accounting
       variables while preserving the default label.
    3. A lightweight nonlinear classifier that captures interactions among
       procurement exposure, demand volatility, payment pressure, and liquidity.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(use_invariant_features=True)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=7,
                        min_samples_leaf=8,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "SymmetryAwareCreditRiskModel":
        """Fit the model on already-augmented or original training data."""
        X_features = add_balance_invariant_features(X)
        self.pipeline.fit(X_features, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities."""
        X_features = add_balance_invariant_features(X)
        return self.pipeline.predict_proba(X_features)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict binary default labels."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_improved_model(random_state: int = 42) -> SymmetryAwareCreditRiskModel:
    """Factory function for the improved model."""
    return SymmetryAwareCreditRiskModel(random_state=random_state)
