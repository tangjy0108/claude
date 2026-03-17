# Value Reversion Strategy Search

Generated: 2026-03-17

Core logic: price stretches away from higher-timeframe value, 15m rejects the stretch, then reverts back toward value.

## Top Validation Candidates

- vr_short | target 1h_poc | ext 2.0 | wick 0.50 | body 0.00 | trend with_4h | cluster tight_poc_cluster | stop 0.00 | hold 24 | val -6.6% | test -8.1% | blind -6.8%
- vr_short | target 1h_poc | ext 2.0 | wick 0.50 | body 0.00 | trend with_4h | cluster tight_poc_cluster | stop 0.00 | hold 16 | val -8.0% | test -9.3% | blind -4.9%
- vr_short | target 1h_poc | ext 1.5 | wick 0.50 | body 0.00 | trend with_4h | cluster tight_poc_cluster | stop 0.00 | hold 24 | val -9.2% | test -9.9% | blind -9.7%
- vr_short | target 1h_poc | ext 1.5 | wick 0.50 | body 0.00 | trend with_4h | cluster tight_poc_cluster | stop 0.00 | hold 16 | val -10.5% | test -10.9% | blind -8.2%
- vr_short | target 1h_poc | ext 2.0 | wick 0.50 | body 0.00 | trend with_4h | cluster tight_poc_cluster | stop 0.00 | hold 8 | val -11.2% | test -9.8% | blind -6.8%
- vr_long | target 1h_poc | ext 2.0 | wick 0.50 | body 0.00 | trend with_4h | cluster tight_poc_cluster | stop 0.00 | hold 24 | val -10.4% | test -15.6% | blind -9.3%
- vr_short | target 1h_poc | ext 2.0 | wick 0.50 | body 0.00 | trend none | cluster tight_poc_cluster | stop 0.00 | hold 24 | val -15.9% | test -26.2% | blind -18.6%
- vr_short | target 1h_poc | ext 1.5 | wick 0.50 | body 0.00 | trend with_4h | cluster tight_poc_cluster | stop 0.00 | hold 8 | val -13.6% | test -11.9% | blind -9.5%
- vr_short | target 1h_poc | ext 2.0 | wick 0.50 | body 0.00 | trend none | cluster tight_poc_cluster | stop 0.00 | hold 16 | val -17.7% | test -27.8% | blind -16.6%
- vr_short | target 1h_poc | ext 1.5 | wick 0.50 | body 0.00 | trend none | cluster tight_poc_cluster | stop 0.00 | hold 24 | val -19.6% | test -28.3% | blind -23.1%
- vr_long | target 1h_poc | ext 1.5 | wick 0.50 | body 0.00 | trend with_4h | cluster tight_poc_cluster | stop 0.00 | hold 24 | val -12.9% | test -15.9% | blind -11.7%
- vr_long | target 1h_poc | ext 2.0 | wick 0.50 | body 0.00 | trend with_4h | cluster tight_poc_cluster | stop 0.00 | hold 16 | val -13.5% | test -15.3% | blind -9.3%
- vr_short | target 1h_poc | ext 1.5 | wick 0.50 | body 0.00 | trend none | cluster tight_poc_cluster | stop 0.00 | hold 16 | val -21.3% | test -29.8% | blind -21.7%
- vr_long | target 1h_poc | ext 2.0 | wick 0.50 | body 0.00 | trend with_4h | cluster tight_poc_cluster | stop 0.00 | hold 8 | val -14.1% | test -13.1% | blind -14.4%
- vr_short | target 1h_poc | ext 2.0 | wick 0.50 | body 0.00 | trend none | cluster tight_poc_cluster | stop 0.00 | hold 8 | val -21.1% | test -25.1% | blind -18.1%

## Survivors

- No value-reversion rule passed the practical filters.