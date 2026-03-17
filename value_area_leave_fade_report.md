# Value-Area Leave Fade Search

Generated: 2026-03-17

## Why This Was Tested

- The high-sample scan showed that following `leave_up/down` in the leave direction was strongly negative.
- This search tests the more interpretable opposite hypothesis: many leave-value events may actually be failed acceptance and should revert back toward value.

## Setup

- Event base: `leave_up`, `leave_down` from the high-sample scan
- Trade direction: fade back toward the value center
- Trend filter is defined relative to the fade trade, not the leave direction
- Exit: either fixed time or target back to center
- Costs: fees + slippage included

## High-Sample Candidates

- fade_up | zone 1h_mid | width 0.75 | trend trade_against_4h | counts 1744/683/339/303
- fade_down | zone 1h_poc | width 1.00 | trend trade_with_4h | counts 1812/790/410/300
- fade_down | zone 1h_poc | width 0.75 | trend trade_with_4h | counts 1935/871/422/313
- fade_up | zone 1h_mid | width 1.00 | trend trade_against_4h | counts 1754/713/342/292
- fade_up | zone 1h_poc | width 0.75 | trend trade_with_4h | counts 1840/1017/428/502
- fade_down | zone 1h_poc | width 1.00 | trend trade_against_4h | counts 1706/1011/372/477
- fade_up | zone 1h_poc | width 1.00 | trend trade_with_4h | counts 1724/952/408/479
- fade_up | zone 1h_poc | width 0.75 | trend trade_against_4h | counts 2049/874/445/342
- fade_down | zone 1h_poc | width 0.75 | trend trade_against_4h | counts 1783/1034/407/505
- fade_up | zone 1h_poc | width 1.00 | trend trade_against_4h | counts 1969/820/394/326
- fade_down | zone 1h_mid | width 0.75 | trend trade_with_4h | counts 1665/759/364/300
- fade_down | zone 1h_mid | width 1.00 | trend trade_with_4h | counts 1680/772/374/299

## Survivors

- No leave-fade rule passed the practical filters yet.

## Best Validation Reads Within High-Sample Set

- fade_up | zone 1h_mid | width 0.75 | trend trade_against_4h | exit time | stop 0.00 | hold 16 | val -26.3% | test -30.8% | blind -31.9%
- fade_down | zone 1h_poc | width 1.00 | trend trade_with_4h | exit time | stop 0.00 | hold 16 | val -28.0% | test -29.4% | blind -31.7%
- fade_down | zone 1h_poc | width 0.75 | trend trade_with_4h | exit time | stop 0.00 | hold 16 | val -30.0% | test -35.0% | blind -24.5%
- fade_up | zone 1h_mid | width 1.00 | trend trade_against_4h | exit time | stop 0.00 | hold 16 | val -31.5% | test -25.9% | blind -32.1%
- fade_up | zone 1h_mid | width 0.75 | trend trade_against_4h | exit time | stop 0.25 | hold 16 | val -31.7% | test -30.7% | blind -36.9%
- fade_up | zone 1h_poc | width 0.75 | trend trade_with_4h | exit time | stop 0.00 | hold 16 | val -33.0% | test -24.3% | blind -19.7%
- fade_down | zone 1h_poc | width 1.00 | trend trade_with_4h | exit time | stop 0.25 | hold 16 | val -33.3% | test -35.7% | blind -35.6%
- fade_up | zone 1h_mid | width 0.75 | trend trade_against_4h | exit time | stop 0.00 | hold 8 | val -33.9% | test -32.6% | blind -33.6%
- fade_down | zone 1h_poc | width 1.00 | trend trade_against_4h | exit time | stop 0.00 | hold 16 | val -34.1% | test -23.4% | blind -11.1%
- fade_up | zone 1h_poc | width 1.00 | trend trade_with_4h | exit time | stop 0.00 | hold 16 | val -34.1% | test -30.6% | blind -8.0%
- fade_up | zone 1h_poc | width 0.75 | trend trade_against_4h | exit time | stop 0.00 | hold 16 | val -34.3% | test -38.1% | blind -28.3%
- fade_down | zone 1h_poc | width 0.75 | trend trade_against_4h | exit time | stop 0.00 | hold 16 | val -34.3% | test -25.8% | blind -19.8%

## Interpretation

- If these fade rules work, it means the broad problem with `leave` was not timing but direction: leave-value was better treated as failed acceptance.
- If these fade rules also fail, then the issue is deeper: raw leave-value may be too noisy even as a contrarian event, and the next improvement should focus on regime or acceptance sequence.

- `value_area_leave_fade_candidates.csv` stores the full search.