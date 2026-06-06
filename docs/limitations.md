# Limitations and Future Work

## Limitations

1. **Synthetic data only.** The dataset is generated from assumptions. It does not represent actual suppliers, agencies, borrowers, or contracts.

2. **Simplified default mechanism.** Real financial distress is affected by macroeconomic conditions, payment networks, industry cycles, legal events, credit access, and management decisions. The synthetic label captures only a simplified subset of these mechanisms.

3. **No real procurement data integration.** The repository does not connect to federal, state, or local procurement datasets. It is designed as a reproducible methodological prototype.

4. **Limited fairness analysis.** The sector risk spread metric is only a diagnostic. It does not establish fairness, compliance, or suitability for real decisions.

5. **No causal claims.** The model is predictive. It should not be interpreted as identifying causal drivers of default.

6. **No automated decision authority.** The prototype should not be used to approve, deny, rank, exclude, or penalize suppliers without extensive validation and governance.

## Future work

- Validate the method using public procurement records and appropriately licensed financial data.
- Add temporal out-of-sample validation across fiscal years.
- Incorporate uncertainty intervals for risk scores.
- Add calibration methods such as isotonic regression or Platt scaling.
- Expand interpretability with permutation importance and partial dependence.
- Evaluate robustness to missing data, outliers, and sector-specific shifts.
- Study human-in-the-loop review workflows for procurement and risk analysts.
- Compare against additional baselines such as random forests, calibrated linear models, and monotonic gradient boosting.
