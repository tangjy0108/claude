# BTC Strategy Research Workspace

## Current Status

This repo is an active research workspace for interpretable multi-asset crypto strategy research on:
- `BTC`
- `ETH`
- `ADA`

Data:
- 15-minute OHLCV

Validation standard:
- `train -> val -> test -> blind`
- fees and slippage included in practical strategy searches

Important:
- Earlier "winner" results from the original pipeline are not treated as production-valid anymore.
- Later research showed that the strongest early results were contaminated by look-ahead bias or did not survive stricter out-of-sample testing.

## What Has Been Learned So Far

### 1. Raw breakout is not enough

Files:
- `breakout_structure_research.py`
- `break_definition_research.py`
- `failed_break_research.py`
- `break_acceptance_research.py`

Summary:
- Simple break events do not produce a stable cross-asset continuation edge.
- Break logic may still matter, but not as a standalone universal strategy.

### 2. Higher-timeframe context helps, but not enough by itself

Files:
- `htf_context_research.py`
- `mtf_formula_research.py`
- `tradable_formula_search.py`
- `specialized_formula_search.py`

Summary:
- `1h` and `4h` context added information.
- The best candidate was a specialized upside continuation setup.
- It still did not become a reliable universal live-ready formula.

### 3. Naive reversion and naive pullback acceptance also failed

Files:
- `value_reversion_strategy_search.py`
- `trend_pullback_acceptance_search.py`
- `research_update_2026-03-17.md`

Summary:
- "Far from value + rejection = revert" was too naive.
- "Trend pullback + one strong 15m bar = continuation" was also too fragile.

### 4. High-sample value-area families are now mapped

Files:
- `value_area_family_scan.py`
- `value_area_family_scan_report.md`
- `value_area_leave_fade_search.py`
- `value_area_leave_fade_report.md`

Summary:
- `leave-value` is a genuinely high-sample family, but too noisy both as continuation and as fade.
- `reenter` is less bad than `leave`, which makes it the better base family for the next iteration.
- Small acceptance sequences help conceptually, but we still need a cleaner way to preserve sample size while improving event quality.

## Active Research Method

The current process is now:

1. Start with a high-sample event family.
2. Measure the baseline behavior first.
3. Diagnose what the baseline is missing.
4. Add one improvement at a time.
5. Require the idea to survive `val`, `test`, and `blind`.
6. Update the repo notes and push after each research round.

This is the opposite of stacking many indicators and hoping a low-sample setup works.

## Current Priority

The next strategy family should focus on:

`high-sample reentry acceptance sequence`

Working idea:
- a higher-timeframe directional bias exists
- price comes back into a `1h/4h` value area from outside
- price regains that area in one direction
- the next few bars confirm that regain instead of immediately failing

The main goal is to find a structure with:
- more trades
- clearer failure modes
- more obvious room for iterative improvement

## Key Research Notes

Start here:
- `strategy_failure_lessons.md`
- `research_update_2026-03-17.md`
- `research_operating_principles.md`

Recent reports:
- `value_reversion_strategy_report.md`
- `trend_pullback_acceptance_report.md`
- `value_area_family_scan_report.md`
- `value_area_leave_fade_report.md`
- `practical_formula_candidate.md`
