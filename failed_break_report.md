# Failed Break vs Successful Break Research

Generated: 2026-03-13

## Setup

- Event family: `range_break`
- Outcome horizon: 8 bars
- Success threshold: signed move >= 0.75 x event ATR%
- Failure threshold: signed move <= -0.75 x event ATR%

## up

- BTC: success 1436, failure 1895
- ETH: success 1586, failure 1869
- ADA: success 1586, failure 1907

### Common Cross-Asset Discriminators

- No feature cleanly separated successful and failed up breaks across all three assets.

### Per-Asset Strongest Gaps

- BTC: atr_ratio_8 (succ 53.0pct vs fail 47.8pct), rv_ratio (succ 53.0pct vs fail 47.8pct), vol_ratio (succ 52.9pct vs fail 47.9pct), di_spread (succ 52.4pct vs fail 48.2pct), ret_4 (succ 52.0pct vs fail 48.5pct)
- ETH: atr_ratio_8 (succ 52.5pct vs fail 47.9pct), rv_ratio (succ 52.4pct vs fail 48.0pct), vol_ratio (succ 52.2pct vs fail 48.2pct), ret_4 (succ 52.2pct vs fail 48.2pct), ret_8 (succ 52.1pct vs fail 48.3pct)
- ADA: rv_ratio (succ 51.6pct vs fail 48.7pct), atr_ratio_8 (succ 51.6pct vs fail 48.7pct), vol_ratio (succ 51.1pct vs fail 49.1pct), range_width_pct (succ 48.9pct vs fail 50.9pct), di_spread (succ 50.8pct vs fail 49.3pct)

## down

- BTC: success 1205, failure 1755
- ETH: success 1342, failure 1848
- ADA: success 1516, failure 1797

### Common Cross-Asset Discriminators

- No feature cleanly separated successful and failed down breaks across all three assets.

### Per-Asset Strongest Gaps

- BTC: atr_ratio_8 (succ 51.9pct vs fail 48.7pct), rv_ratio (succ 51.7pct vs fail 48.8pct), ret_4 (succ 48.5pct vs fail 51.1pct), vol_ratio (succ 51.5pct vs fail 49.0pct), ret_8 (succ 48.6pct vs fail 51.0pct)
- ETH: drift_vs_atr_8 (succ 48.8pct vs fail 50.9pct), range_width_pct (succ 49.0pct vs fail 50.7pct), rv_ratio (succ 51.0pct vs fail 49.3pct), atr_ratio_8 (succ 50.9pct vs fail 49.3pct), adx (succ 49.2pct vs fail 50.6pct)
- ADA: range_width_pct (succ 47.6pct vs fail 52.1pct), ret_8 (succ 52.4pct vs fail 48.0pct), atr_pct (succ 47.7pct vs fail 52.0pct), ret_16 (succ 52.0pct vs fail 48.3pct), ret_4 (succ 51.9pct vs fail 48.4pct)

## Interpretation

- If the same features separate successful and failed breaks across BTC, ETH, and ADA, those features are strong candidates for a transferable breakout filter.
- If separation is weak, the better path may be to trade failure/reversion directly instead of trying to predict continuation.
- `failed_break_summary.csv` contains the raw discriminator table for follow-up modeling.