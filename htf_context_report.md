# Higher-Timeframe Context Research

Generated: 2026-03-16

## Setup

- 15m event family: `range_break`
- Outcome horizon: 8 bars
- Success/failure threshold: 0.75 x ATR%
- Higher timeframe: 4h
- HTF context: trend alignment, support/resistance pivots, Fibonacci retracement cluster, rolling POC proxy
- Note: `POC proxy` is an OHLCV approximation of a volume-by-price dense zone, not true exchange position data.

## up

- BTC: success 1436, failure 1895
- ETH: success 1586, failure 1869
- ADA: success 1586, failure 1907

### Common Cross-Asset HTF Features

- `dist_pivot_barrier_atr` is consistently lower for successful up breaks across assets (avg gap -0.647).
- `range_extension` is consistently lower for successful up breaks across assets (avg gap -0.616).
- `dist_opposing_range_side_atr` is consistently lower for successful up breaks across assets (avg gap -0.505).
- `dist_poc_atr` is consistently lower for successful up breaks across assets (avg gap -0.112).
- `near_poc` is consistently higher for successful up breaks across assets (avg gap 0.019).
- `near_pivot_barrier` is consistently higher for successful up breaks across assets (avg gap 0.017).

### Per-Asset Strongest Gaps

- BTC: dist_pivot_barrier_atr (succ 2.765 vs fail 4.312), range_extension (succ 7.125 vs fail 8.396), dist_opposing_range_side_atr (succ 14.673 vs fail 15.198), dist_poc_atr (succ 7.160 vs fail 7.278), dist_nearest_fib_atr (succ 4.011 vs fail 4.100)
- ETH: dist_opposing_range_side_atr (succ 14.424 vs fail 15.164), range_extension (succ 7.238 vs fail 7.673), dist_pivot_barrier_atr (succ 3.140 vs fail 3.309), dist_poc_atr (succ 7.079 vs fail 7.206), near_pivot_barrier (succ 0.114 vs fail 0.096)
- ADA: dist_opposing_range_side_atr (succ 13.135 vs fail 13.383), dist_pivot_barrier_atr (succ 3.926 vs fail 4.150), range_extension (succ 7.451 vs fail 7.593), dist_poc_atr (succ 6.285 vs fail 6.376), dist_nearest_fib_atr (succ 3.498 vs fail 3.424)

## down

- BTC: success 1205, failure 1755
- ETH: success 1342, failure 1848
- ADA: success 1516, failure 1797

### Common Cross-Asset HTF Features

- `trend_align` is consistently higher for successful down breaks across assets (avg gap 0.051).
- `near_pivot_barrier` is consistently higher for successful down breaks across assets (avg gap 0.020).
- `near_poc` is consistently higher for successful down breaks across assets (avg gap 0.018).

### Per-Asset Strongest Gaps

- BTC: dist_opposing_range_side_atr (succ 12.217 vs fail 13.207), range_extension (succ 8.046 vs fail 8.744), dist_pivot_barrier_atr (succ 4.363 vs fail 4.914), dist_poc_atr (succ 5.946 vs fail 6.450), dist_nearest_fib_atr (succ 3.165 vs fail 3.446)
- ETH: range_extension (succ 8.088 vs fail 8.422), dist_pivot_barrier_atr (succ 4.583 vs fail 4.897), dist_opposing_range_side_atr (succ 12.919 vs fail 12.694), dist_poc_atr (succ 6.187 vs fail 6.376), dist_nearest_fib_atr (succ 3.317 vs fail 3.237)
- ADA: dist_opposing_range_side_atr (succ 13.628 vs fail 13.010), dist_pivot_barrier_atr (succ 4.200 vs fail 3.980), dist_poc_atr (succ 6.314 vs fail 6.140), range_extension (succ 7.633 vs fail 7.462), dist_nearest_fib_atr (succ 3.402 vs fail 3.249)

## Interpretation

- This study tests whether `big timeframe first, 15m second` adds information to break quality classification.
- If successful breaks align with HTF trend and occur away from opposing HTF barriers, that supports a continuation framework.
- If failed breaks cluster near HTF pivots, fib clusters, or POC zones, that supports a fade-after-failed-break framework.
- `htf_context_summary.csv` stores the raw context-gap table for follow-up modeling.