# Break Acceptance / Rejection Research

Generated: 2026-03-13

## Setup

- Event family: `range_break`
- Outcome horizon: 8 bars
- Success/failure threshold: 0.75 x ATR%
- Focus: event-bar quality rather than earlier context

## up

- BTC: success 1436, failure 1895
- ETH: success 1586, failure 1869
- ADA: success 1586, failure 1907

### Common Cross-Asset Discriminators

- No event-bar feature cleanly separated successful and failed up breaks across all three assets.

### Per-Asset Strongest Gaps

- BTC: bar_return_atr (succ 53.0pct vs fail 47.8pct), vol_ratio (succ 52.9pct vs fail 47.9pct), range_expansion (succ 52.7pct vs fail 48.0pct), break_strength_atr (succ 52.5pct vs fail 48.1pct), body_frac (succ 51.3pct vs fail 49.0pct)
- ETH: vol_ratio (succ 52.2pct vs fail 48.2pct), range_expansion (succ 52.1pct vs fail 48.3pct), bar_return_atr (succ 51.8pct vs fail 48.5pct), break_strength_atr (succ 51.5pct vs fail 48.7pct), body_frac (succ 50.4pct vs fail 49.7pct)
- ADA: range_expansion (succ 52.3pct vs fail 48.1pct), bar_return_atr (succ 51.9pct vs fail 48.4pct), vol_ratio (succ 51.1pct vs fail 49.1pct), close_extreme_frac (succ 49.6pct vs fail 50.4pct), rejection_wick_frac (succ 51.2pct vs fail 50.5pct)

## down

- BTC: success 1205, failure 1755
- ETH: success 1342, failure 1848
- ADA: success 1516, failure 1797

### Common Cross-Asset Discriminators

- No event-bar feature cleanly separated successful and failed down breaks across all three assets.

### Per-Asset Strongest Gaps

- BTC: vol_ratio (succ 51.5pct vs fail 49.0pct), range_expansion (succ 51.2pct vs fail 49.2pct), bar_return_atr (succ 51.2pct vs fail 49.2pct), break_strength_atr (succ 51.1pct vs fail 49.3pct), close_extreme_frac (succ 50.5pct vs fail 49.7pct)
- ETH: close_extreme_frac (succ 51.8pct vs fail 48.7pct), rejection_wick_frac (succ 48.3pct vs fail 51.3pct), body_frac (succ 51.3pct vs fail 49.1pct), vol_ratio (succ 50.8pct vs fail 49.4pct), break_strength_atr (succ 50.6pct vs fail 49.6pct)
- ADA: break_strength_atr (succ 49.7pct vs fail 50.3pct), rejection_wick_frac (succ 50.6pct vs fail 50.0pct), close_extreme_frac (succ 49.8pct vs fail 50.2pct), vol_ratio (succ 50.2pct vs fail 49.9pct), bar_return_atr (succ 50.1pct vs fail 49.9pct)

## Interpretation

- If event-bar acceptance features are more stable than broad pre-event context, the tradable edge may come from filtering breaks by acceptance quality.
- If even event-bar features remain weak, the more robust research path is likely direct fade/reversion modeling after a break.
- `break_acceptance_summary.csv` stores the raw event-bar discriminator table.