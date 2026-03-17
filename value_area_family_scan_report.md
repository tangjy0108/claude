# Value-Area High-Sample Family Scan

Generated: 2026-03-17

## Goal

- Start from broad, high-sample value-area event families instead of narrow pattern stacking.
- Measure baseline tradability first.
- Compare simple sequence logic against raw re-entry / leave-value events.

## Setup

- Value references: `1h_poc`, `1h_mid`
- Value band widths: `0.75 ATR`, `1.00 ATR`
- Families: `reenter`, `leave`, `hold2`
- Trend filter: none vs aligned 4h trend
- Exit: next-bar open entry, fixed 8 or 16 bar hold, fees and slippage included
- Sample targets per asset: train>=300, val>=120, test>=120, blind>=60

## High-Sample Families

- leave_up | zone 1h_poc | width 0.75 | trend none | min counts train/val/test/blind = 3889/1944/1073/948
- leave_down | zone 1h_poc | width 0.75 | trend none | min counts train/val/test/blind = 3778/1974/988/929
- leave_up | zone 1h_poc | width 1.00 | trend none | min counts train/val/test/blind = 3693/1818/984/920
- leave_down | zone 1h_poc | width 1.00 | trend none | min counts train/val/test/blind = 3600/1874/911/883
- leave_down | zone 1h_mid | width 1.00 | trend none | min counts train/val/test/blind = 3243/1705/823/802
- leave_up | zone 1h_mid | width 1.00 | trend none | min counts train/val/test/blind = 3273/1666/800/773
- leave_down | zone 1h_mid | width 0.75 | trend none | min counts train/val/test/blind = 3167/1682/796/773
- leave_up | zone 1h_mid | width 0.75 | trend none | min counts train/val/test/blind = 3198/1603/808/768
- leave_up | zone 1h_poc | width 0.75 | trend with_4h | min counts train/val/test/blind = 2049/874/445/342
- leave_down | zone 1h_poc | width 0.75 | trend with_4h | min counts train/val/test/blind = 1783/1034/407/506
- leave_up | zone 1h_poc | width 1.00 | trend with_4h | min counts train/val/test/blind = 1969/820/394/326
- leave_down | zone 1h_poc | width 1.00 | trend with_4h | min counts train/val/test/blind = 1706/1011/372/478

## Strongest Sample-Rich Candidates

- No high-sample family passed the practical out-of-sample filters yet.

## Best Validation Reads Within High-Sample Families

- reenter_up | zone 1h_poc | width 0.75 | trend with_4h | hold 16 | counts 645/315/160/113 | val -30.0% | test -38.0% | blind -21.7%
- reenter_down | zone 1h_mid | width 0.75 | trend none | hold 16 | counts 723/392/172/171 | val -34.0% | test -37.8% | blind -18.0%
- reenter_up | zone 1h_mid | width 0.75 | trend none | hold 8 | counts 637/355/175/182 | val -34.1% | test -32.6% | blind 1.8%
- reenter_up | zone 1h_poc | width 0.75 | trend with_4h | hold 8 | counts 645/315/160/113 | val -35.5% | test -42.1% | blind -27.8%
- leave_up | zone 1h_poc | width 1.00 | trend with_4h | hold 16 | counts 1969/820/394/326 | val -35.5% | test -48.7% | blind -36.9%
- leave_down | zone 1h_mid | width 0.75 | trend with_4h | hold 16 | counts 1503/924/320/387 | val -37.5% | test -34.0% | blind -53.5%
- reenter_down | zone 1h_mid | width 0.75 | trend none | hold 8 | counts 723/392/172/171 | val -37.9% | test -35.4% | blind -16.3%
- reenter_up | zone 1h_mid | width 0.75 | trend none | hold 16 | counts 637/355/175/182 | val -39.0% | test -35.5% | blind -8.1%
- leave_up | zone 1h_poc | width 0.75 | trend with_4h | hold 16 | counts 2049/874/445/342 | val -40.5% | test -43.7% | blind -38.1%
- reenter_down | zone 1h_poc | width 0.75 | trend with_4h | hold 16 | counts 604/366/161/205 | val -40.9% | test -45.9% | blind -44.8%
- leave_down | zone 1h_mid | width 1.00 | trend with_4h | hold 16 | counts 1558/934/334/418 | val -41.0% | test -27.8% | blind -54.3%
- leave_up | zone 1h_mid | width 1.00 | trend with_4h | hold 16 | counts 1756/713/342/292 | val -41.1% | test -45.9% | blind -36.7%

## Interpretation

- `reenter` tests raw regain of value from outside the band.
- `leave` tests whether leaving value itself is directional enough.
- `hold2` tests a minimal acceptance sequence without collapsing into a low-sample pattern.
- If `hold2` beats raw `reenter` while keeping sample size healthy, that supports the idea that acceptance is a sequence rather than a single bar.
- If all high-sample families stay weak, the next improvement should focus on better value definition or better regime segmentation, not more indicator stacking.

- `value_area_family_scan_summary.csv` stores the full scan.