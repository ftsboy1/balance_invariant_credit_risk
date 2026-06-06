"""Synthetic data generator for supplier credit-risk modeling.

The generator creates realistic but fully synthetic firm-quarter records. It is
not intended to represent any specific company, agency, borrower, or procurement
program. The purpose is to make a reproducible research benchmark that combines
credit-risk variables, public-procurement exposure, and supply-chain volatility.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic panel data generation."""

    n_suppliers: int = 1800
    n_quarters: int = 4
    random_state: int = 42


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def generate_supplier_credit_data(config: GeneratorConfig = GeneratorConfig()) -> pd.DataFrame:
    """Generate synthetic supplier-level credit-risk data.

    The simulated default label is driven by conventional financial stress,
    demand volatility, public-contract concentration, and late-payment pressure.
    Several raw financial variables are intentionally scale-dependent so that
    the improved method can test whether balance/ratio features reduce sensitivity
    to accounting-scale changes.
    """
    rng = np.random.default_rng(config.random_state)
    records: list[dict[str, float | int | str]] = []

    sectors = np.array(["health", "transport", "it", "construction", "food", "energy"])
    sector_risk = {
        "health": -0.10,
        "transport": 0.05,
        "it": -0.05,
        "construction": 0.22,
        "food": 0.08,
        "energy": 0.12,
    }

    for supplier_id in range(config.n_suppliers):
        sector = rng.choice(sectors)
        firm_size = rng.lognormal(mean=2.1, sigma=0.75)
        management_quality = rng.normal(0, 1)
        base_procurement_reliance = rng.beta(2.0, 3.5)
        leverage_tendency = rng.normal(0.0, 0.7)
        cash_tendency = rng.normal(0.0, 0.6)

        for quarter in range(1, config.n_quarters + 1):
            macro_pressure = 0.15 * np.sin(quarter / config.n_quarters * np.pi)
            revenue = firm_size * rng.lognormal(mean=3.2 + 0.04 * quarter, sigma=0.35)
            demand_volatility = np.clip(rng.gamma(2.2, 0.18) + 0.08 * macro_pressure, 0.02, 1.8)
            contract_concentration = np.clip(base_procurement_reliance + rng.normal(0, 0.08), 0.0, 0.98)
            receivable_days = np.clip(rng.normal(48 + 22 * contract_concentration + 10 * demand_volatility, 13), 10, 130)
            inventory_days = np.clip(rng.normal(42 + 18 * demand_volatility + 5 * (sector == "construction"), 10), 5, 120)
            operating_margin = np.clip(rng.normal(0.11 - 0.06 * demand_volatility + 0.025 * management_quality, 0.055), -0.22, 0.34)
            leverage_ratio = np.clip(sigmoid(np.array([0.3 + leverage_tendency + 0.7 * demand_volatility]))[0], 0.04, 0.96)
            current_ratio = np.clip(np.exp(rng.normal(0.55 + cash_tendency - 0.35 * leverage_ratio, 0.25)), 0.35, 4.5)
            cash = revenue * np.clip(rng.normal(0.12 + 0.08 * current_ratio - 0.04 * demand_volatility, 0.05), 0.01, 0.65)
            debt = revenue * leverage_ratio * rng.uniform(0.8, 1.35)
            assets = revenue * rng.uniform(0.85, 1.55)
            liabilities = debt + revenue * rng.uniform(0.05, 0.35)
            procurement_share = np.clip(contract_concentration + rng.normal(0, 0.04), 0.0, 1.0)
            supplier_criticality = np.clip(rng.beta(2.2, 4.0) + 0.25 * procurement_share, 0, 1)
            late_payment_pressure = np.clip((receivable_days - 45) / 85 + rng.normal(0, 0.08), 0, 1)

            logit = (
                -3.10
                + 1.45 * leverage_ratio
                - 0.72 * current_ratio
                - 2.20 * operating_margin
                + 0.85 * demand_volatility
                + 0.78 * procurement_share
                + 0.95 * late_payment_pressure
                + 0.38 * supplier_criticality
                + sector_risk[str(sector)]
                - 0.20 * management_quality
                + macro_pressure
            )
            default_probability = sigmoid(np.array([logit]))[0]
            default_12m = int(rng.random() < default_probability)

            records.append(
                {
                    "supplier_id": supplier_id,
                    "quarter": quarter,
                    "sector": str(sector),
                    "revenue": revenue,
                    "cash": cash,
                    "debt": debt,
                    "assets": assets,
                    "liabilities": liabilities,
                    "operating_margin": operating_margin,
                    "current_ratio": current_ratio,
                    "receivable_days": receivable_days,
                    "inventory_days": inventory_days,
                    "demand_volatility": demand_volatility,
                    "procurement_share": procurement_share,
                    "supplier_criticality": supplier_criticality,
                    "late_payment_pressure": late_payment_pressure,
                    "default_12m": default_12m,
                }
            )

    return pd.DataFrame.from_records(records)


def save_synthetic_data(output_path: str | Path, config: GeneratorConfig = GeneratorConfig()) -> Path:
    """Generate and save the synthetic dataset to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_supplier_credit_data(config)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    save_synthetic_data(Path("data") / "synthetic_supplier_credit.csv")
