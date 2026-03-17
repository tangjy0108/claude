# Specialized Formula Search

Generated: 2026-03-16

This report trains separate formulas for each trade family and direction.

## cont_up

- features: f15_bar_return_atr, f15_range_expansion, f15_vol_ratio, f1h_pivot_proximity, f1h_poc_proximity, f4h_trend_align, f4h_pivot_proximity
- best validation candidate: thr 0.650, hold 32
- val ann 3.1%, test ann 3.0%, blind ann 24.0%

## cont_down

- features: f15_bar_return_atr, f15_body_frac, f15_close_extreme, f15_neg_rejection_wick, f15_vol_ratio, f1h_trend_align, f1h_pivot_proximity, f1h_poc_proximity, f1h_fib_proximity, f4h_trend_align, f4h_pivot_proximity
- best validation candidate: thr 0.650, hold 4
- val ann 0.3%, test ann 0.0%, blind ann -1.1%

## fade_up

- features: f15_bar_return_atr, f15_range_expansion, f15_vol_ratio, f1h_pivot_proximity, f1h_poc_proximity, f4h_trend_align, f4h_pivot_proximity
- best validation candidate: thr 0.380, hold 4
- val ann -1.7%, test ann -2.9%, blind ann -21.2%

## fade_down

- features: f15_bar_return_atr, f15_body_frac, f15_close_extreme, f15_neg_rejection_wick, f15_vol_ratio, f1h_trend_align, f1h_pivot_proximity, f1h_poc_proximity, f1h_fib_proximity, f4h_trend_align, f4h_pivot_proximity
- best validation candidate: thr 0.380, hold 24
- val ann 2.7%, test ann -0.2%, blind ann 0.6%

## Survivors

- cont_up thr 0.650 hold 32 | val 3.1% | test 3.0% | blind 24.0%
- cont_up thr 0.650 hold 12 | val 0.8% | test 1.1% | blind 18.3%
- cont_up thr 0.650 hold 16 | val 0.2% | test 2.3% | blind 19.3%
- cont_up thr 0.650 hold 24 | val 0.1% | test 2.0% | blind 22.6%
- fade_down thr 0.380 hold 32 | val 1.9% | test 0.0% | blind 1.4%
- fade_down thr 0.380 hold 12 | val 0.8% | test 0.3% | blind 1.4%
- fade_down thr 0.380 hold 8 | val 0.6% | test 0.4% | blind 0.7%
- fade_down thr 0.380 hold 4 | val 0.1% | test 0.4% | blind 0.8%