"""Preprocessing utilities and symmetry-aware feature construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "default_12m"
ID_COLUMNS = ["supplier_id"]
CATEGORICAL_COLUMNS = ["sector"]
RAW_NUMERIC_COLUMNS = [
    "quarter",
    "revenue",
    "cash",
    "debt",
    "assets",
    "liabilities",
    "operating_margin",
    "current_ratio",
    "receivable_days",
    "inventory_days",
    "demand_volatility",
    "procurement_share",
    "supplier_criticality",
    "late_payment_pressure",
]


@dataclass(frozen=True)
class SplitData:
    """Container for train-test arrays and metadata."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def add_balance_invariant_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add financially meaningful invariant features.

    These features use ratios and normalized stress indicators. They are designed
    to preserve risk information while reducing artificial sensitivity to firm
    size or currency-scale transformations.
    """
    out = df.copy()
    eps = 1e-6
    out["cash_to_assets"] = out["cash"] / (out["assets"] + eps)
    out["debt_to_assets"] = out["debt"] / (out["assets"] + eps)
    out["liabilities_to_assets"] = out["liabilities"] / (out["assets"] + eps)
    out["cash_to_debt"] = out["cash"] / (out["debt"] + eps)
    out["revenue_to_assets"] = out["revenue"] / (out["assets"] + eps)
    out["working_capital_proxy"] = out["current_ratio"] - out["liabilities_to_assets"]
    out["collection_inventory_stress"] = (out["receivable_days"] + out["inventory_days"]) / 180.0
    out["supply_chain_exposure"] = out["procurement_share"] * out["supplier_criticality"]
    out["volatility_exposure"] = out["demand_volatility"] * out["procurement_share"]
    out["payment_volatility_interaction"] = out["late_payment_pressure"] * out["demand_volatility"]
    return out


def make_counterfactual_scale_augmentations(df: pd.DataFrame, random_state: int = 42, copies: int = 1) -> pd.DataFrame:
    """Create accounting-scale counterfactuals for training.

    The target and ratio-based risk should remain unchanged when revenue, cash,
    debt, assets, and liabilities are jointly rescaled. Adding these copies helps
    the improved model learn that risk should not be driven by arbitrary scale.
    """
    rng = np.random.default_rng(random_state)
    raw = df.copy()
    augmented = [raw]
    scale_cols = ["revenue", "cash", "debt", "assets", "liabilities"]
    for _ in range(copies):
        copied = raw.copy()
        scales = rng.lognormal(mean=0.0, sigma=0.35, size=len(copied))
        for col in scale_cols:
            copied[col] = copied[col].to_numpy() * scales
        augmented.append(copied)
    return pd.concat(augmented, ignore_index=True)


def build_preprocessor(use_invariant_features: bool) -> ColumnTransformer:
    """Build the scikit-learn preprocessing graph."""
    numeric_columns = list(RAW_NUMERIC_COLUMNS)
    if use_invariant_features:
        # Drop raw scale-dependent accounting fields and rely on ratios plus
        # operational variables. This makes the improved model less sensitive
        # to arbitrary unit or size rescaling.
        numeric_columns = [
            c for c in RAW_NUMERIC_COLUMNS
            if c not in ["revenue", "cash", "debt", "assets", "liabilities"]
        ]
        numeric_columns += [
            "cash_to_assets",
            "debt_to_assets",
            "liabilities_to_assets",
            "cash_to_debt",
            "revenue_to_assets",
            "working_capital_proxy",
            "collection_inventory_stress",
            "supply_chain_exposure",
            "volatility_exposure",
            "payment_volatility_interaction",
        ]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric_columns),
            ("categorical", categorical_pipe, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )


def split_by_supplier(df: pd.DataFrame, test_size: float = 0.25, random_state: int = 42) -> SplitData:
    """Create a supplier-level split to avoid leakage across quarters."""
    rng = np.random.default_rng(random_state)
    supplier_ids = df["supplier_id"].unique()
    rng.shuffle(supplier_ids)
    n_test = int(len(supplier_ids) * test_size)
    test_ids = set(supplier_ids[:n_test])
    train_mask = ~df["supplier_id"].isin(test_ids)
    feature_columns = [c for c in df.columns if c not in [TARGET, *ID_COLUMNS]]
    return SplitData(
        X_train=df.loc[train_mask, feature_columns].reset_index(drop=True),
        X_test=df.loc[~train_mask, feature_columns].reset_index(drop=True),
        y_train=df.loc[train_mask, TARGET].reset_index(drop=True),
        y_test=df.loc[~train_mask, TARGET].reset_index(drop=True),
    )
