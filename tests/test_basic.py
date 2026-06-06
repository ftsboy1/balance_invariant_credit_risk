"""Basic tests for the research prototype."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import GeneratorConfig, generate_supplier_credit_data
from src.model import build_improved_model
from src.preprocessing import add_balance_invariant_features, split_by_supplier


def test_data_generator_has_expected_columns() -> None:
    df = generate_supplier_credit_data(GeneratorConfig(n_suppliers=50, n_quarters=2, random_state=1))
    expected = {"supplier_id", "sector", "revenue", "debt", "demand_volatility", "default_12m"}
    assert expected.issubset(df.columns)
    assert len(df) == 100
    assert set(df["default_12m"].unique()).issubset({0, 1})


def test_invariant_features_are_created() -> None:
    df = generate_supplier_credit_data(GeneratorConfig(n_suppliers=10, n_quarters=1, random_state=2))
    enriched = add_balance_invariant_features(df.drop(columns=["default_12m", "supplier_id"]))
    assert "debt_to_assets" in enriched.columns
    assert np.isfinite(enriched["debt_to_assets"]).all()


def test_improved_model_predicts_probabilities() -> None:
    df = generate_supplier_credit_data(GeneratorConfig(n_suppliers=120, n_quarters=2, random_state=3))
    split = split_by_supplier(df, test_size=0.25, random_state=3)
    model = build_improved_model(random_state=3)
    model.fit(split.X_train, split.y_train)
    scores = model.predict_proba(split.X_test)[:, 1]
    assert len(scores) == len(split.y_test)
    assert np.all((scores >= 0) & (scores <= 1))
