# Research Operating Principles

## Why This Exists

This file locks in the current research process so the project does not drift back into:
- low-sample pattern hunting
- random indicator stacking
- overfitting a narrow setup before understanding the base event

## Core Rule

Start from a high-sample method first.

That means:
- choose an event family that appears often enough across assets
- study its baseline behavior
- identify what it is missing
- only then add filters or structural conditions

The question is not:
- "What new rule can we try next?"

The question is:
- "What is the broad repeatable behavior, and what prevents it from being tradable yet?"

## Sample-First Standard

Before a strategy family deserves detailed optimization, it should ideally have enough observations per asset:

- `train`: at least 300 events
- `val`: at least 120 events
- `test`: at least 120 events
- `blind`: at least 60 events

These are working targets, not hard laws, but the default should be:
- prefer a broader, more common structure
- avoid building on a rare event unless there is a very strong reason

## Research Loop

### Step 1: Define the broad event family

Examples:
- range interaction
- value-area re-entry
- pullback into trend support/resistance
- failed acceptance near a value zone

At this stage, keep the definition broad.

### Step 2: Measure baseline behavior

For the raw family, measure:
- sample count by asset and split
- continuation vs reversal behavior
- cost-adjusted expectancy
- where it fails
- whether failure is uniform or regime-specific

Do this before adding many filters.

### Step 3: Explain the failure

Every weak baseline should lead to a diagnosis such as:
- wrong location
- wrong direction filter
- acceptance too shallow
- value proxy too crude
- event is real but timing is too early
- event is tradable only in one asset or one regime

If we cannot explain the failure, we should not keep piling on indicators.

### Step 4: Add one improvement at a time

Valid improvements include:
- better location
- better acceptance definition
- multi-bar confirmation
- regime filter
- exit logic change

Avoid changing many things at once.

### Step 5: Re-test out of sample

Every improvement must still be checked on:
- `val`
- `test`
- `blind`

If a rule only improves validation, it is not a real improvement.

## Interpretation Rule

Indicators are proxies, not causes.

So the research should describe the underlying market logic first:
- trend
- value
- acceptance
- rejection
- overextension
- failed participation

Then use indicators only as measurement tools.

## Documentation Rule

At the end of each research round:

1. Update the current findings in a top-level note.
2. Record what failed and why.
3. Record what the next iteration should change.
4. Commit and push the repo to GitHub.

This prevents silent drift and makes the project handoff-friendly.

## Current Direction

The current best process direction is:

- do not abandon break logic entirely
- do not treat break logic as the whole strategy
- search for a higher-sample structural family
- most likely around `value-area re-acceptance sequence`

That is the next place where explainability and iteration quality look strongest.
