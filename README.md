# Balance-Invariant Supplier Credit Risk

## Project overview

This repository is a focused research prototype for **early-warning credit risk modeling among suppliers exposed to public-procurement and supply-chain volatility**. It uses fully synthetic firm-quarter data to compare a transparent baseline method with an improved symmetry-aware modeling approach.

The prototype is designed to be small enough to run on a normal laptop while still demonstrating a reproducible applied analytics workflow: data generation, preprocessing, baseline modeling, improved modeling, evaluation, visualization, methodology documentation, and tests.

## Research problem

Public agencies and critical service providers depend on financially stable suppliers. A supplier with elevated default risk can disrupt procurement, delay essential projects, and weaken supply-chain resilience. The research problem is:

> Can a lightweight credit-risk model improve default-risk prediction for procurement-exposed suppliers while reducing sensitivity to arbitrary accounting-scale changes in balance-sheet variables?

The project focuses on a single prediction task: **12-month supplier default-risk classification** using synthetic financial, procurement, and supply-chain indicators.

## Why the topic matters

Supplier financial distress is relevant to public-sector continuity, infrastructure delivery, emergency procurement, and resilience of essential goods and services. A practical early-warning model can help analysts identify elevated-risk suppliers for further review. This repository does not automate lending, procurement awards, or exclusion decisions; it demonstrates a research method for risk analytics and robustness testing.

## Repository structure

```text
balance_invariant_credit_risk/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
git clone <your-repository-url>
cd balance_invariant_credit_risk
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the complete experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

The experiment creates:

```text
data/synthetic_supplier_credit.csv
outputs/metrics.csv
outputs/test_predictions.csv
outputs/metric_comparison.png
outputs/calibration_curve.png
```

## Methodology summary

The experiment compares two approaches:

1. **Baseline method:** Logistic regression using raw financial, procurement, and supply-chain variables.
2. **Improved method:** A symmetry-aware random-forest model that uses balance-invariant ratio features and counterfactual accounting-scale augmentation.

The improved method is motivated by a practical modeling issue: financial risk should not change only because accounting-scale variables such as revenue, cash, debt, assets, and liabilities are jointly rescaled. The model therefore adds ratio features such as debt-to-assets, cash-to-assets, supply-chain exposure, and payment-volatility interaction. It also trains with counterfactual copies where scale-dependent accounting fields are jointly rescaled while the default label is preserved.

## Evaluation metrics

The project reports:

- ROC-AUC
- Average precision
- Brier score
- F1 score
- Precision
- Recall
- Accounting-scale stability mean absolute error
- Sector-level risk spread diagnostic

The scale-stability metric is especially important for this prototype because it evaluates whether predictions are robust to artificial rescaling of balance-sheet variables.

## Example output

A typical run prints a table similar to:

```text
Experiment complete.
Data saved to: data/synthetic_supplier_credit.csv
Metrics saved to: outputs/metrics.csv
                         model  roc_auc  average_precision  brier_score     f1  precision  recall  scale_stability_mae  sector_risk_spread
  baseline_logistic_regression    0.xxx              0.xxx        0.xxx  0.xxx      0.xxx   0.xxx                0.xxx               0.xxx
symmetry_aware_random_forest    0.xxx              0.xxx        0.xxx  0.xxx      0.xxx   0.xxx                0.xxx               0.xxx
```

Exact results may vary slightly across Python and scikit-learn versions.

## Limitations

This is a research prototype using synthetic data. It should not be used for real credit, procurement, lending, or vendor-management decisions without validation on appropriate real-world data, governance review, fairness analysis, and domain expert oversight. The synthetic labels encode assumptions and are not evidence of real supplier behavior.

## Future work

Future extensions could include validation on public procurement and financial-statement datasets, stronger calibration methods, temporal validation by fiscal year, uncertainty intervals for risk scores, interpretable feature attribution, and policy-aware human review workflows.

## Disclaimer

This repository is a research prototype. It is intended to demonstrate a reproducible technical approach to credit-risk analytics, not to provide financial advice, legal advice, procurement recommendations, or automated decision-making.
