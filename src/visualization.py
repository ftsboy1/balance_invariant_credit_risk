"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve


def plot_metric_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Create a bar chart comparing baseline and improved metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = metrics_df.set_index("model")[["roc_auc", "average_precision", "f1", "recall"]]
    ax = plot_df.plot(kind="bar", figsize=(9, 5), rot=0)
    ax.set_title("Credit-risk model comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def plot_calibration(y_true, score_dict: dict[str, object], output_path: str | Path) -> Path:
    """Plot calibration curves for fitted models."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, risk_scores in score_dict.items():
        prob_true, prob_pred = calibration_curve(y_true, risk_scores, n_bins=8, strategy="quantile")
        ax.plot(prob_pred, prob_true, marker="o", label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", label="perfect calibration")
    ax.set_xlabel("Mean predicted risk")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration diagnostic")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path
