# Research Update 2026-03-17

## What was tested

This round focused on more interpretable, mechanism-first ideas instead of raw breakout classification.

### 1. Value Reversion

Hypothesis:
- Price stretches away from a higher-timeframe value proxy.
- A 15m rejection bar appears.
- Price reverts back toward value.

Implementation:
- File: `value_reversion_strategy_search.py`
- Main target tested first: `1h_poc`
- Entry: next-bar open after 15m rejection
- Validation standard: `val -> test -> blind`, with fees and slippage

Result:
- No survivor passed the practical filters.
- The strongest validation candidates still turned negative in `test` and `blind`.

Interpretation:
- "Far from value + rejection bar" is too naive.
- A stretched move is not enough by itself to imply re-acceptance of value.
- The value proxy may be incomplete, or the actual mechanism is not simple reversion to `1h_poc`.

### 2. Trend Pullback Acceptance

Hypothesis:
- A real higher-timeframe trend already exists.
- Price pulls back into a higher-timeframe value/support area.
- A 15m bar shows acceptance back in the trend direction.
- That re-acceptance should be more tradable than the original breakout.

Implementation:
- File: `trend_pullback_acceptance_search.py`
- Zones tested: `1h_poc`, `1h_mid`, `4h_pivot`
- Trend filter: aligned `1h + 4h`
- Acceptance proxies:
  - directional body
  - close location inside the bar
  - reclaim over `ema10` or previous bar high/low
- Exit styles:
  - fixed time exit
  - return to prior 32-bar swing

Result:
- No survivor passed the practical filters.
- The closest candidates were mostly:
  - `tpa_long`
  - near `4h_pivot`
  - with a strong close and `prev_high` reclaim
- But those candidates had two problems:
  - out-of-sample performance turned negative
  - sample size was too small to trust

Interpretation:
- The broader idea is still plausible.
- The weak point is the acceptance proxy, not the existence of trend or value.
- A single 15m bar is probably too thin to represent true acceptance.

## Key lessons added this round

### Lesson 1

Breakout failure does not automatically imply mean reversion success.

If a breakout framework is weak, the opposite trade is not automatically strong. Both sides can fail if the event definition is shallow.

### Lesson 2

Value is not the same thing as a price level.

Using `POC`, `range_mid`, or one pivot as a value proxy is useful, but still incomplete. Value likely needs:
- location
- participation
- acceptance sequence

Not just one static reference level.

### Lesson 3

Acceptance is probably a sequence, not a candle.

The best pullback candidates clustered around `4h_pivot`, which is meaningful. But using one 15m bar to declare "accepted" was too fragile.

That suggests the next model should test:
- multi-bar acceptance
- hold-above / hold-below behavior
- failed retest after reclaim
- expansion after re-entry into value

### Lesson 4

Interpretability is helping narrow the search space.

Even though this round did not produce a deployable strategy, it ruled out two tempting but shallow shortcuts:
- "stretched move + rejection = reversion"
- "trend pullback + one strong candle = continuation"

That is useful because it points us toward a better question:

What sequence shows that the market has actually accepted a direction again?

## Current best reading of the market logic

The working hypothesis now is:

1. Raw break is not enough.
2. Raw stretch away from value is not enough.
3. Raw one-bar reclaim is not enough.
4. The real edge, if it exists cross-asset, may live in how price behaves around value over a short sequence of bars.

That means the next research direction should be:

- study `acceptance sequence` around `1h/4h` value areas
- test whether re-entry plus hold is stronger than single-bar trigger
- use break logic only as one component inside a broader structure, not as the whole strategy

## Immediate next step

Build a new study around:

`value-area re-acceptance sequence`

Example structure:
- higher-timeframe trend or directional bias exists
- price pulls back into `1h/4h` value area
- price re-enters the area or exits it in trend direction
- the next 2 to 4 bars hold that regain instead of immediately rejecting it
- trade only after the sequence confirms acceptance

## Process update

The research process is now explicitly tightened:

1. Start from a higher-sample event family.
2. Study the raw baseline first.
3. Explain what is missing before adding filters.
4. Prefer one structural improvement at a time.
5. End each round with:
   - a written update
   - a recorded next step
   - a GitHub push

This is meant to stop the project from drifting into low-sample rule stacking.
