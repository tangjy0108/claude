# Tradable Formula Search

Generated: 2026-03-16

## Goal

- Search for a formula that survives practical event-trading backtests, not just classification.
- Costs assumed: fee 0.0500% per side + slippage 0.0500% per side.
- Strategy family: 15m range-break events traded on next-bar open, fixed time exit.

## Formula Used For Search

`AcceptanceProb = sigmoid(intercept + sum(weight_i * z(feature_i)))`

- intercept = -0.2746
- f15_bar_return_atr: weight 0.2028, z = (x - 1.323515) / 0.622063
- f15_body_frac: weight -0.0610, z = (x - 0.719784) / 0.167034
- f15_vol_ratio: weight 0.0329, z = (x - 2.376698) / 1.391783
- f1h_trend_align: weight 0.0676, z = (x - 0.581037) / 0.493389
- f1h_pivot_proximity: weight 0.1057, z = (x - -2.336181) / 2.506335
- f1h_poc_proximity: weight 0.0579, z = (x - -3.292429) / 2.470801
- f1h_fib_proximity: weight 0.0572, z = (x - -2.366263) / 1.936751
- f4h_trend_align: weight 0.0942, z = (x - 0.544927) / 0.497978
- f4h_poc_proximity: weight -0.0354, z = (x - -6.390860) / 5.630864

## Best Validation Candidates

- cont_up | thr 0.600 | hold 12 | val ann 0.5% | val sharpe -0.37 | test ann 0.9% | blind ann 16.0%
- cont_up | thr 0.580 | hold 12 | val ann -0.2% | val sharpe -0.34 | test ann 1.3% | blind ann 19.7%
- cont_up | thr 0.600 | hold 16 | val ann -0.1% | val sharpe -0.51 | test ann 2.4% | blind ann 16.6%
- cont_up | thr 0.620 | hold 24 | val ann -0.7% | val sharpe -0.19 | test ann 2.2% | blind ann 17.5%
- cont_up | thr 0.600 | hold 24 | val ann -0.5% | val sharpe -0.40 | test ann 2.8% | blind ann 18.8%
- fade_down | thr 0.380 | hold 16 | val ann -0.9% | val sharpe -0.03 | test ann -4.3% | blind ann -25.1%
- cont_up | thr 0.580 | hold 16 | val ann -1.1% | val sharpe -0.56 | test ann 3.1% | blind ann 19.9%
- fade_down | thr 0.380 | hold 12 | val ann -1.9% | val sharpe -0.10 | test ann -3.3% | blind ann -25.6%
- cont_up | thr 0.580 | hold 24 | val ann -1.2% | val sharpe -0.44 | test ann 4.7% | blind ann 23.1%
- cont_up | thr 0.620 | hold 16 | val ann -1.1% | val sharpe -0.32 | test ann 2.0% | blind ann 14.8%

## Selection

- No candidate cleared the practical filters on validation, test, and blind. No tradable formula is being recommended yet.

## Notes

- A candidate is only acceptable if it stays positive after costs across validation, test, and blind windows.
- `tradable_formula_candidates.csv` stores the searched rules and out-of-sample metrics.
- `tradable_formula_final.csv` stores the search formula itself.