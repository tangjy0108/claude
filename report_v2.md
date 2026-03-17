# S5_Combined v2 — Fixed Strategy Report

Generated: 2026-03-13 | Version: v2_fixed

## Bug Fixes Applied

| # | Bug | Fix |
|---|-----|-----|
| 1 | Look-ahead bias in pivot detection | Causal: at bar i only read pivot[i-lookback] |
| 2 | FVG can form after BOS | Now require FVG created_bar < BOS bar |
| 3 | SL from signal close, not fill | SL anchored to open[i+1] (actual fill) |

## Performance Comparison: v1 (buggy) vs v2 (fixed)

| Phase | v1 Sharpe | v2 Sharpe | Change |
|-------|-----------|-----------|--------|
| Train | 6.568 | -0.864 | -7.432 |
| Val | 7.461 | -1.879 | -9.340 |
| Test | 5.292 | -1.632 | -6.924 |

## v2 Final Performance Table

| Metric | Train | Val | Test |
|--------|-------|-----|------|
| Sharpe | -0.8638 | -1.8785 | -1.6316 |
| Ann Return | -39.7% | -62.3% | -45.4% |
| Max Drawdown | -87.3% | -87.4% | -72.5% |
| Win Rate | 31.4% | 28.7% | 34.6% |
| # Trades | 1210 | 953 | 1157 |
| Profit Factor | 0.8717 | 0.8459 | 0.8508 |
| Avg RR | 2.3054 | 2.4693 | 2.2019 |
| Avg Hold (h) | 12.1000 | 9.6900 | 9.4000 |
| Monthly Min | 23 | 29 | 36 |
| Monthly Max | 50 | 49 | 57 |
| Monthly Avg | 33.6000 | 39.7000 | 48.2000 |

**v2 Winner Params:** `{'lookback': 10, 'fvg_window': 15, 'rsi_period': 14, 'rsi_ob': 70, 'rsi_os': 40, 'atr_mult_sl': 2.0, 'rr_ratio': 2.5}`

## Overfitting Check

- Val Sharpe: -3.0784
- Test Sharpe: -1.6316
- 0.6 x Val: -1.8470
- Result: **OK - NO OVERFITTING**

## Threshold Checks

- [FAIL] Sharpe > 1.0
- [FAIL] Ann Ret > 30%
- [FAIL] Max DD < 25%
- [FAIL] Win Rate > 45%
- [PASS] Test Trades>=200
- [PASS] Train Trades>=300
- [PASS] Val Trades>=200
- [PASS] Monthly Min>=8
- [PASS] Monthly Max<=200

## Stress Tests

| Period | Sharpe | Trades | Pass (>0.5) |
|--------|--------|--------|------------|
| bull | -1.796 | 671 | NO |
| bear | -3.753 | 542 | NO |
| ranging | -1.505 | 496 | NO |

## Slippage Sensitivity (v2, Test Set)

| Slippage | Sharpe | Ann Return | Max DD | Drop vs Baseline |
|----------|--------|-----------|--------|-----------------|
| 0% (baseline) | -1.6316 | -45.4% | -72.5% | - |
| 0.05% | -3.2545 | -68.7% | -90.8% | 99.5% |
| 0.10% | -4.8268 | -81.9% | -96.9% | 195.8% |
| 0.20% | -7.8413 | -94.0% | -99.6% | 380.6% |

> **0.1% slippage drop: 195.8%** — Strategy STILL sensitive to costs after fixing look-ahead. Further refinement needed.

## Files

- `research_v2.py` — Fixed pipeline
- `report_v2.md` — This file
- `charts/equity_curve.png`, `charts/monthly_trades.png`
- `charts/market_regime_performance.png`
- `charts/v1_vs_v2_comparison.png` — Visual comparison of buggy vs fixed