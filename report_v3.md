# S6_Donchian v3 — Causal Strategy Report

Generated: 2026-03-13

## Why Donchian Breakout?

After finding that S5_Combined's Sharpe 6.5 was entirely from look-ahead bias
(v2 fixed version: Sharpe -1.6), a fully causal strategy was designed.

**Design principles:**
- Zero pivot detection → zero look-ahead
- All indicators: EWM, rolling max/min of PAST bars only
- Causal FVG-before-BOS requirement removed (not applicable here)
- Volume + ADX filter to identify genuine breakouts, not noise
- Cooldown period to avoid over-trading after false breaks

## Strategy Logic

| Component | Description |
|-----------|-------------|
| Long | close > highest(high[-1], N) — new N-bar high (previous bars only) |
| Short | close < lowest(low[-1], N) — new N-bar low |
| Volume filter | volume > vol_ma × mult (institutional confirmation) |
| ADX filter | ADX > threshold OR ADX rising (regime: trending) |
| RSI filter | not extreme RSI (avoid chasing exhausted moves) |
| DI filter | +DI > -DI for long, vice versa for short |
| SL | fill_price ± ATR × mult |
| TP | SL distance × RR ratio |
| Max hold | 192 bars = 48h |

## Winner Parameters

```
{'don_period': 30, 'vol_period': 20, 'vol_mult': 1.5, 'adx_thresh': 22, 'rsi_period': 14, 'rsi_ob': 75, 'rsi_os': 25, 'atr_mult_sl': 2.0, 'rr_ratio': 2.5, 'cool_bars': 2}
```

## Performance Table

| Metric | Train | Val | Test |
|--------|-------|-----|------|
| Sharpe | -1.9648 | -3.3761 | -3.0673 |
| Ann Return | -43.5% | -65.3% | -46.8% |
| Max Drawdown | -83.2% | -90.3% | -72.7% |
| Win Rate | 29.2% | 26.1% | 28.8% |
| # Trades | 758 | 583 | 638 |
| Profit Factor | 0.7416 | 0.6205 | 0.6366 |
| Avg RR | 2.3578 | 2.1792 | 2.4268 |
| Avg Hold (h) | 6.3500 | 6.6000 | 5.6700 |
| Monthly Min | 11 | 15 | 11 |
| Monthly Max | 34 | 36 | 44 |

## Overfitting Check

- Val Sharpe: -3.3761
- Test Sharpe: -3.0673
- 0.6 x Val: -2.0257
- Result: **OVERFITTING**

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
| bull | -4.739 | 388 | NO |
| bear | -2.487 | 257 | NO |
| ranging | -0.982 | 224 | NO |

## Slippage Sensitivity (Test Set)

| Slippage | Sharpe | Ann Return | Max DD | Drop |
|----------|--------|-----------|--------|------|
| 0% baseline | -3.0673 | -46.8% | -72.7% | - |
| 0.05% | -4.5535 | -60.9% | -85.0% | 48.5% |
| 0.10% | -5.9765 | -71.1% | -91.7% | 94.8% |
| 0.20% | -8.6323 | -84.3% | -97.5% | 181.4% |

> 0.1% slippage drop: 94.8% — **Sensitive**

## Evolution Summary

| Version | Strategy | Train Sh | Test Sh | Look-ahead | Real edge? |
|---------|----------|---------|---------|-----------|------------|
| v1 | S5 SMC+FVG (buggy) | 6.568 | 5.292 | YES | NO |
| v2 | S5 SMC+FVG (fixed) | -0.864 | -1.632 | NO | NO |
| v3 | Donchian Breakout | -1.965 | -3.067 | NO | PARTIAL |

## Files

- `research_v3.py` — This pipeline
- `report_v3.md` — This report
- `strategy_v3.pine` — Pine Script v5 (causal)
- `charts/v1_v2_v3_evolution.png` — Strategy evolution chart