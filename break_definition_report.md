# Break Definition Comparison

Generated: 2026-03-13

## Compared Definitions

- `range_break`: close breaks prior 20-bar high/low by 0.25 ATR
- `structure_break`: close breaks last confirmed swing high/low by 0.10 ATR
- `ema_flip`: 20 EMA / 50 EMA regime crossover with aligned price and slope

## Cross-Asset Comparison


## ema_flip

### up

- Event counts: BTC 2587, ETH 2561, ADA 2501
- 4 bars: `weak_continuation` (BTC 45.0%, ETH 43.9%, ADA 45.8%)
- 8 bars: `weak_continuation` (BTC 46.3%, ETH 47.3%, ADA 46.3%)
- 16 bars: `weak_continuation` (BTC 48.6%, ETH 45.9%, ADA 48.2%)
- 32 bars: `weak_continuation` (BTC 49.2%, ETH 50.0%, ADA 48.3%)

### down

- Event counts: BTC 2590, ETH 2596, ADA 2516
- 4 bars: `weak_continuation` (BTC 44.6%, ETH 44.8%, ADA 45.8%)
- 8 bars: `weak_continuation` (BTC 45.6%, ETH 46.0%, ADA 46.8%)
- 16 bars: `weak_continuation` (BTC 45.5%, ETH 46.3%, ADA 47.8%)
- 32 bars: `weak_continuation` (BTC 46.2%, ETH 47.8%, ADA 49.7%)


## range_break

### up

- Event counts: BTC 5149, ETH 5251, ADA 5212
- 4 bars: `weak_continuation` (BTC 43.8%, ETH 45.2%, ADA 44.9%)
- 8 bars: `weak_continuation` (BTC 43.7%, ETH 45.5%, ADA 45.2%)
- 16 bars: `weak_continuation` (BTC 43.8%, ETH 45.8%, ADA 46.4%)
- 32 bars: `weak_continuation` (BTC 45.6%, ETH 47.3%, ADA 47.5%)

### down

- Event counts: BTC 4545, ETH 4794, ADA 4983
- 4 bars: `reversal` (BTC 42.6%, ETH 43.5%, ADA 43.5%)
- 8 bars: `reversal` (BTC 41.1%, ETH 43.1%, ADA 44.5%)
- 16 bars: `weak_continuation` (BTC 41.6%, ETH 43.2%, ADA 45.6%)
- 32 bars: `weak_continuation` (BTC 42.6%, ETH 44.4%, ADA 46.6%)


## structure_break

### up

- Event counts: BTC 7700, ETH 7900, ADA 7509
- 4 bars: `weak_continuation` (BTC 46.8%, ETH 47.1%, ADA 46.7%)
- 8 bars: `weak_continuation` (BTC 45.7%, ETH 46.8%, ADA 46.6%)
- 16 bars: `weak_continuation` (BTC 46.2%, ETH 47.3%, ADA 47.1%)
- 32 bars: `weak_continuation` (BTC 47.6%, ETH 48.2%, ADA 46.9%)

### down

- Event counts: BTC 6991, ETH 7040, ADA 7468
- 4 bars: `weak_continuation` (BTC 44.1%, ETH 45.1%, ADA 43.8%)
- 8 bars: `reversal` (BTC 44.0%, ETH 44.4%, ADA 44.8%)
- 16 bars: `weak_continuation` (BTC 43.5%, ETH 45.3%, ADA 45.4%)
- 32 bars: `weak_continuation` (BTC 44.6%, ETH 46.0%, ADA 47.1%)

## Best Candidates

- up: `range_break` has the strongest average deviation from random at 8 bars (5.20 points from 50 on average).
- down: `range_break` has the strongest average deviation from random at 8 bars (7.10 points from 50 on average).

## Interpretation

- This report answers `break of what?` by comparing range, structure, and EMA-regime definitions.
- The best next step is not to assume one definition is correct, but to keep the one that shows the most stable post-event behavior across assets.
- `break_definition_summary.csv` stores the raw continuation / failure table for the next failed-vs-successful study.