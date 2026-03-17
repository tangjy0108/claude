# Trend Pullback Acceptance Search

Generated: 2026-03-17

Core logic: higher-timeframe trend already exists, price pulls back into value, then 15m re-accepts the trend direction.

## Top Validation Candidates

- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.75 | trigger prev_high | wick 0.10 | vol 1.00 | exit time | stop 0.00 | hold 16 | val 0.2% | test -0.5% | blind -0.4%
- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.75 | trigger prev_high | wick 0.10 | vol 1.00 | exit to_swing | stop 0.00 | hold 16 | val 0.5% | test -0.5% | blind -0.4%
- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.60 | trigger prev_high | wick 0.10 | vol 1.00 | exit to_swing | stop 0.00 | hold 8 | val 0.3% | test -0.8% | blind -0.3%
- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.75 | trigger prev_high | wick 0.10 | vol 1.00 | exit to_swing | stop 0.00 | hold 8 | val 0.2% | test -0.5% | blind -0.3%
- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.60 | trigger prev_high | wick 0.10 | vol 1.00 | exit time | stop 0.00 | hold 8 | val -0.0% | test -0.8% | blind -0.3%
- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.60 | trigger prev_high | wick 0.10 | vol 1.00 | exit to_swing | stop 0.00 | hold 16 | val 0.4% | test -0.8% | blind -0.4%
- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.75 | trigger prev_high | wick 0.10 | vol 1.00 | exit time | stop 0.00 | hold 8 | val -0.0% | test -0.5% | blind -0.3%
- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.60 | trigger prev_high | wick 0.10 | vol 1.00 | exit time | stop 0.00 | hold 16 | val 0.2% | test -0.8% | blind -0.4%
- tpa_long | zone 1h_mid | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.75 | trigger ema10 | wick 0.10 | vol 1.00 | exit to_swing | stop 0.00 | hold 16 | val 0.1% | test -1.5% | blind -0.2%
- tpa_long | zone 1h_mid | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.75 | trigger ema10 | wick 0.10 | vol 1.00 | exit time | stop 0.00 | hold 16 | val 0.1% | test -1.4% | blind -0.5%
- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.75 | trigger ema10 | wick 0.10 | vol 1.00 | exit to_swing | stop 0.00 | hold 8 | val 0.0% | test 0.0% | blind 0.0%
- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.75 | trigger ema10 | wick 0.10 | vol 1.00 | exit to_swing | stop 0.00 | hold 16 | val 0.0% | test 0.0% | blind 0.0%
- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.60 | trigger ema10 | wick 0.10 | vol 1.00 | exit to_swing | stop 0.00 | hold 16 | val 0.0% | test 0.0% | blind 0.0%
- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.60 | trigger ema10 | wick 0.10 | vol 1.00 | exit to_swing | stop 0.00 | hold 8 | val 0.0% | test 0.0% | blind 0.0%
- tpa_long | zone 4h_pivot | trend both | pullback 1.5 | zone_thr 1.00 | body 0.20 | close_pos 0.60 | trigger ema10 | wick 0.10 | vol 1.00 | exit time | stop 0.00 | hold 16 | val 0.0% | test 0.0% | blind 0.0%

## Survivors

- No trend-pullback-acceptance rule passed the practical filters.