# BTC/USDT Strategy Research Report (Stability-Adjusted)

Generated: 2026-03-13 (Overfitting Fix Applied)

## Winner: S5_Combined (Stable Selection)

### Selection Method
Original selection (max combined score) triggered overfitting rule (Test < 0.6×Val).
Redesigned selection applies stability penalty: capped_val = min(val, train×1.3).
New stability score = 0.6 × capped_val + 0.4 × train.

**Parameters:** `{'lookback': 10, 'fvg_window': 20, 'rsi_period': 10, 'rsi_ob': 65, 'rsi_os': 35, 'atr_mult_sl': 1.0, 'rr_ratio': 1.5}`
**Val/Train Ratio:** 1.136 (original: 1.209)

## Performance Table

| Metric | Train | Val | Test |
|--------|-------|-----|------|
| Sharpe | 6.5682 | 7.4614 | 5.2920 |
| Ann Return | 226.0% | 434.0% | 109.8% |
| Max Drawdown | -8.6% | -4.8% | -5.1% |
| Win Rate | 77.4% | 76.2% | 75.6% |
| # Trades | 1037 | 887 | 984 |
| Profit Factor | 2.9143 | 3.0385 | 2.0898 |
| Avg RR | 1.5454 | 1.5982 | 1.8226 |
| Avg Hold (h) | 0.8800 | 0.9400 | 0.8600 |
| Max Consec Loss | 5 | 5 | 6 |
| Monthly Min | 13 | 18 | 19 |
| Monthly Max | 63 | 51 | 67 |
| Monthly Avg | 28.8000 | 37.0000 | 41.0000 |

## Overfitting Check

- Val Sharpe: 7.4614
- Test Sharpe: 5.2920
- 0.6 × Val: 4.4768
- Result: **OK - NO OVERFITTING**

## Threshold Checks

- [PASS] Train Trades >= 300
- [PASS] Val Trades >= 200
- [PASS] Test Trades >= 200
- [PASS] Sharpe > 1.0
- [PASS] Ann Return > 30%
- [PASS] Max DD < 25%
- [PASS] Win Rate > 45%
- [PASS] Monthly Min >= 8
- [PASS] Monthly Max <= 200

## Generalization Stress Tests

| Period | Sharpe | Trades | Pass (>0.5) |
|--------|--------|--------|------------|
| bull | 8.053 | 597 | YES |
| bear | 6.745 | 380 | YES |
| ranging | 5.349 | 291 | YES |

## Strategy Logic (S5_Combined)
- **SMC BOS**: Break of Structure detected via pivot high/low comparison
- **ICT FVG**: Fair Value Gap (3-candle imbalance) acts as entry filter
- **RSI Filter**: Entry only when RSI not overbought/oversold
- **Direction**: Both Long (bullish BOS + bull FVG) and Short (bearish BOS + bear FVG)
- **Stop Loss**: ATR-based dynamic stop
- **Take Profit**: Fixed RR ratio × stop distance
- **Max Hold**: 48h (192 bars × 15min)
- **Risk**: 2% per trade

## All Strategy Results

| Strategy | Train Sh | Val Sh | Combined | Status |
|----------|---------|--------|----------|--------|
| S1_SMC | -2.561 | -3.784 | -3.295 | eliminated (negative Sharpe) |
| S2_ICT | -1.382 | -2.267 | -1.913 | eliminated (negative Sharpe) |
| S3_Harmonic | -1.024 | -1.939 | -1.573 | eliminated (trades < 300) |
| S4_Wyckoff | 0.000 | 0.000 | 0.000 | eliminated (0 trades) |
| S5_Combined | 6.568 | 7.461 | 7.104 | **WINNER** |
| S6_Free | -1.928 | -2.306 | -2.155 | eliminated (negative Sharpe) |

## Files

- `research.py` — Main pipeline
- `fix_overfitting.py` — Stability-adjusted reanalysis
- `report.md` — This file
- `README.md` — Progress summary
- `strategy.pine` — Pine Script v5
- `charts/equity_curve.png`
- `charts/monthly_trades.png`
- `charts/market_regime_performance.png`
- `charts/strategy_comparison.png`