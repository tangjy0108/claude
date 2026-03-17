# Breakout / Breakdown Structure Research

Generated: 2026-03-13

## Setup

- Assets: BTC, ETH, ADA
- Event definition: close breaks prior 20-bar high/low by more than 0.25 ATR
- Cooldown: 8 bars
- Focus: pre-event structure first, post-event behavior second

## Asset Event Counts

- BTC up: 5149 events
- BTC down: 4544 events
- ETH up: 5250 events
- ETH down: 4793 events
- ADA up: 5211 events
- ADA down: 4983 events

## Upside Breakouts

### Common Pre-Event Features

- `close_loc` is consistently elevated before up events (avg percentile 98.5).
- `break_dist_up_atr` is consistently elevated before up events (avg percentile 98.4).
- `rsi` is consistently elevated before up events (avg percentile 94.5).
- `di_spread` is consistently elevated before up events (avg percentile 91.2).
- `drift_vs_atr_8` is consistently elevated before up events (avg percentile 89.7).
- `ret_4` is consistently elevated before up events (avg percentile 89.5).
- `ret_8` is consistently elevated before up events (avg percentile 86.9).
- `vol_ratio` is consistently elevated before up events (avg percentile 85.4).

### Less-Trivial Structural Features

- `vol_ratio` is consistently elevated across assets before up events (avg percentile 85.4).
- `atr_ratio_8` is consistently elevated across assets before up events (avg percentile 73.3).
- `compression_32` is consistently depressed across assets before up events (avg percentile 38.8).

### Post-Event Consistency

- 4 bars: `mixed` (BTC 43.8%, ETH 45.3%, ADA 44.9%)
- 8 bars: `mixed` (BTC 43.7%, ETH 45.5%, ADA 45.2%)
- 16 bars: `mixed` (BTC 43.8%, ETH 45.8%, ADA 46.4%)
- 32 bars: `mixed` (BTC 45.6%, ETH 47.4%, ADA 47.5%)

### Per-Asset Notes

- BTC: close_loc=98.6pct, break_dist_up_atr=98.5pct, rsi=94.6pct, di_spread=91.2pct, drift_vs_atr_8=90.0pct. 4b cont 43.8% / mean 0.005%, 8b cont 43.7% / mean -0.014%, 16b cont 43.8% / mean -0.025%, 32b cont 45.6% / mean -0.009%.
- ETH: close_loc=98.5pct, break_dist_up_atr=98.5pct, rsi=94.4pct, di_spread=91.1pct, ret_4=89.6pct. 4b cont 45.3% / mean 0.037%, 8b cont 45.5% / mean 0.023%, 16b cont 45.8% / mean 0.018%, 32b cont 47.4% / mean 0.051%.
- ADA: close_loc=98.4pct, break_dist_up_atr=98.3pct, rsi=94.5pct, di_spread=91.2pct, drift_vs_atr_8=89.7pct. 4b cont 44.9% / mean 0.024%, 8b cont 45.2% / mean -0.002%, 16b cont 46.4% / mean 0.041%, 32b cont 47.5% / mean 0.069%.

## Downside Breakdowns

### Common Pre-Event Features

- `close_loc` is consistently depressed before down events (avg percentile 1.3).
- `break_dist_dn_atr` is consistently elevated before down events (avg percentile 98.6).
- `rsi` is consistently depressed before down events (avg percentile 4.9).
- `di_spread` is consistently depressed before down events (avg percentile 8.0).
- `drift_vs_atr_8` is consistently depressed before down events (avg percentile 9.1).
- `ret_4` is consistently depressed before down events (avg percentile 9.5).
- `vol_ratio` is consistently elevated before down events (avg percentile 88.6).
- `ret_8` is consistently depressed before down events (avg percentile 11.8).

### Less-Trivial Structural Features

- `vol_ratio` is consistently elevated across assets before down events (avg percentile 88.6).
- `atr_ratio_8` is consistently elevated across assets before down events (avg percentile 79.0).

### Post-Event Consistency

- 4 bars: `reversal` (BTC 42.6%, ETH 43.5%, ADA 43.5%)
- 8 bars: `reversal` (BTC 41.1%, ETH 43.1%, ADA 44.5%)
- 16 bars: `mixed` (BTC 41.6%, ETH 43.2%, ADA 45.6%)
- 32 bars: `mixed` (BTC 42.6%, ETH 44.4%, ADA 46.6%)

### Per-Asset Notes

- BTC: close_loc=1.2pct, break_dist_dn_atr=98.8pct, rsi=4.6pct, di_spread=7.7pct, drift_vs_atr_8=8.5pct. 4b cont 42.6% / mean -0.023%, 8b cont 41.1% / mean -0.059%, 16b cont 41.6% / mean -0.092%, 32b cont 42.6% / mean -0.127%.
- ETH: close_loc=1.3pct, break_dist_dn_atr=98.7pct, rsi=4.7pct, di_spread=7.8pct, drift_vs_atr_8=8.8pct. 4b cont 43.5% / mean -0.008%, 8b cont 43.1% / mean -0.048%, 16b cont 43.2% / mean -0.061%, 32b cont 44.4% / mean -0.097%.
- ADA: close_loc=1.4pct, break_dist_dn_atr=98.5pct, rsi=5.3pct, di_spread=8.5pct, drift_vs_atr_8=9.9pct. 4b cont 43.5% / mean -0.056%, 8b cont 44.5% / mean -0.052%, 16b cont 45.6% / mean -0.085%, 32b cont 46.6% / mean -0.125%.

## Interpretation

- If common pre-event features exist across BTC, ETH, and ADA, they are better candidates for a transferable structure-based strategy.
- If pre-event commonality is weak but post-event behavior is consistent, the better strategy angle may be reaction after the break rather than prediction before it.
- `breakout_structure_summary.csv` contains the raw percentile and continuation tables for follow-up modeling.