# Multi-Timeframe Break Acceptance Formula

Generated: 2026-03-16

## Goal

- Build one interpretable formula for 15m range breaks.
- Include `1h` and `4h` context, not just 15m event-bar features.
- Optimize for cross-asset robustness across BTC, ETH, ADA.

## Model Comparison (Leave-One-Asset-Out)

### 15m only

- Mean AUC: 0.525
- Mean top-20% success rate: 48.1%
- Mean bottom-20% success rate: 42.6%
- ADA: AUC 0.507, top20 47.8%, bottom20 45.5%
- BTC: AUC 0.542, top20 47.3%, bottom20 38.8%
- ETH: AUC 0.525, top20 49.1%, bottom20 43.5%

### 15m + 4h

- Mean AUC: 0.533
- Mean top-20% success rate: 48.6%
- Mean bottom-20% success rate: 40.0%
- ADA: AUC 0.520, top20 48.7%, bottom20 43.4%
- BTC: AUC 0.548, top20 48.7%, bottom20 36.3%
- ETH: AUC 0.530, top20 48.3%, bottom20 40.3%

### 15m + 1h + 4h

- Mean AUC: 0.542
- Mean top-20% success rate: 49.0%
- Mean bottom-20% success rate: 38.1%
- ADA: AUC 0.532, top20 50.1%, bottom20 42.1%
- BTC: AUC 0.553, top20 47.9%, bottom20 34.3%
- ETH: AUC 0.541, top20 49.1%, bottom20 37.9%

## Chosen Formula

The final score is a logistic regression on standardized features:

`AcceptanceProb = sigmoid(intercept + sum(weight_i * z(feature_i)))`

Chosen features:
- `f15_break_strength`
- `f15_bar_return_atr`
- `f15_range_expansion`
- `f15_vol_ratio`
- `f1h_pivot_proximity`
- `f1h_poc_proximity`
- `f4h_trend_align`

### Final Coefficients

- intercept = -0.2464
- f15_break_strength: 0.0326
- f15_bar_return_atr: 0.0774
- f15_range_expansion: -0.0371
- f15_vol_ratio: 0.0439
- f1h_pivot_proximity: 0.0647
- f1h_poc_proximity: 0.0531
- f4h_trend_align: 0.0739

### Feature Scaling For z(feature)

- f15_break_strength: z = (x - 0.771917) / 0.531828
- f15_bar_return_atr: z = (x - 1.318465) / 0.611570
- f15_range_expansion: z = (x - 1.837760) / 0.712013
- f15_vol_ratio: z = (x - 2.416235) / 1.483635
- f1h_pivot_proximity: z = (x - -2.475393) / 2.753819
- f1h_poc_proximity: z = (x - -3.353008) / 2.641753
- f4h_trend_align: z = (x - 0.538719) / 0.498499

## Reading The Formula

- Positive weights increase the chance that a break is accepted and continues.
- Negative weights increase the chance that the break fails.
- If `1h + 4h` beats `15m only`, then higher-timeframe context is adding real information.

## Notes

- This formula is a research score, not a production strategy yet.
- It only predicts `success` vs `failure` for the current event definition: 15m `range_break`.
- `mtf_formula_dataset.csv` stores the event-level training data.
- `mtf_formula_coefficients.csv` stores the final formula and scaler values.