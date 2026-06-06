"""Run the reproducible research experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import build_baseline_model
from src.data_generator import GeneratorConfig, save_synthetic_data
from src.evaluation import evaluate_model
from src.model import build_improved_model
from src.preprocessing import add_balance_invariant_features, make_counterfactual_scale_augmentations, split_by_supplier
from src.visualization import plot_calibration, plot_metric_comparison


def main() -> None:
    """Generate data, train models, evaluate, and save outputs."""
    data_dir = PROJECT_ROOT / "data"
    output_dir = PROJECT_ROOT / "outputs"
    data_path = data_dir / "synthetic_supplier_credit.csv"
    output_dir.mkdir(parents=True, exist_ok=True)

    save_synthetic_data(data_path, GeneratorConfig(n_suppliers=1800, n_quarters=4, random_state=42))
    df = pd.read_csv(data_path)
    split = split_by_supplier(df, test_size=0.25, random_state=42)

    baseline = build_baseline_model()
    baseline.fit(split.X_train, split.y_train)

    X_train_aug = make_counterfactual_scale_augmentations(split.X_train, random_state=42, copies=1)
    y_train_aug = pd.concat([split.y_train, split.y_train], ignore_index=True)
    improved = build_improved_model(random_state=42)
    improved.fit(X_train_aug, y_train_aug)

    baseline_metrics = evaluate_model(baseline, split.X_test, split.y_test)
    improved_metrics = evaluate_model(improved, split.X_test, split.y_test)
    metrics_df = pd.DataFrame(
        [
            {"model": "baseline_logistic_regression", **baseline_metrics},
            {"model": "symmetry_aware_random_forest", **improved_metrics},
        ]
    )
    metrics_path = output_dir / "metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    baseline_scores = baseline.predict_proba(split.X_test)[:, 1]
    improved_scores = improved.predict_proba(split.X_test)[:, 1]
    prediction_df = split.X_test[["sector", "quarter", "procurement_share", "demand_volatility"]].copy()
    prediction_df["y_true"] = split.y_test.to_numpy()
    prediction_df["baseline_risk"] = baseline_scores
    prediction_df["improved_risk"] = improved_scores
    prediction_df.to_csv(output_dir / "test_predictions.csv", index=False)

    plot_metric_comparison(metrics_df, output_dir / "metric_comparison.png")
    plot_calibration(
        split.y_test,
        {
            "baseline": baseline_scores,
            "symmetry-aware": improved_scores,
        },
        output_dir / "calibration_curve.png",
    )

    print("Experiment complete.")
    print(f"Data saved to: {data_path.relative_to(PROJECT_ROOT)}")
    print(f"Metrics saved to: {metrics_path.relative_to(PROJECT_ROOT)}")
    print(metrics_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
