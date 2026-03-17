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

### 3. High-Sample Value-Area Family Scan

Hypothesis:
- Before doing more narrow strategy work, we should identify a broad event family with enough samples.
- Then we can study what that family is missing.

Implementation:
- File: `value_area_family_scan.py`
- Families tested:
  - `reenter`
  - `leave`
  - `hold2`
- Value references:
  - `1h_poc`
  - `1h_mid`
- Also compared:
  - no trend filter
  - aligned `4h` trend

Result:
- This step succeeded in finding truly high-sample families.
- `leave_up/down` were the largest by far.
- `reenter_up/down` also met the sample targets across many variants.
- `hold2` sometimes improved the raw re-entry family, but sample size dropped.
- No high-sample family passed the practical trading filters.

Interpretation:
- This was still useful because it changed the quality of the search.
- We are no longer guessing on tiny event counts.
- Broadly:
  - `leave` was the most common family, but also very noisy
  - `reenter` was less bad than `leave`
  - `4h` trend alignment reduced damage materially
  - `hold2` helped in some `1h_poc` comparisons, which supports the idea that acceptance is a sequence

### 4. Leave-Value Fade Test

Hypothesis:
- If following `leave_up/down` is bad, maybe those events are better treated as failed acceptance and faded back to value.

Implementation:
- File: `value_area_leave_fade_search.py`
- Event base:
  - `leave_up`
  - `leave_down`
- Trade:
  - opposite direction, back toward the value center
- Exit:
  - fixed time
  - or target back to center

Result:
- No leave-fade rule passed the practical filters.
- It was still better than following raw `leave` in many cases, but still negative.
- `time` exit was better than `to_center`.
- `4h` trend context improved the fade rules a lot, but not enough.

Interpretation:
- This matters because it tells us the problem with `leave` is deeper than "we traded the wrong direction."
- Raw leave-value is not just mis-signed.
- It is probably too noisy as a first-order event, even when treated as a contrarian setup.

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

### Lesson 5

Not every weak momentum family becomes good when reversed.

This round tested that directly:
- `leave-value continuation` was bad
- `leave-value fade` was also bad

That means the problem is not only directional choice.
The event family itself may be too noisy, too early, or too shallow.

## Current best reading of the market logic

The working hypothesis now is:

1. Raw break is not enough.
2. Raw stretch away from value is not enough.
3. Raw one-bar reclaim is not enough.
4. Raw leave-value is too noisy, even when reversed.
5. The real edge, if it exists cross-asset, may live in how price behaves around value over a short sequence of bars after re-entry.

That means the next research direction should be:

- study `reentry -> hold / retest / confirmation` around `1h/4h` value areas
- prioritize `reenter` over `leave` as the base event family
- test whether re-entry plus hold is stronger than single-bar trigger
- use break logic only as one component inside a broader structure, not as the whole strategy

## Immediate next step

Build the next study around:

`high-sample reentry acceptance sequence`

Example structure:
- higher-timeframe trend or directional bias exists
- price moves from outside value back into or back through a `1h/4h` value area
- the next 1 to 3 bars hold that regain instead of immediately rejecting it
- an optional retest does not fail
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
