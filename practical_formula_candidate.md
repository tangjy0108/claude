# Practical Formula Candidate

Generated: 2026-03-16

## Status

This is the strongest formula candidate found so far after:
- train / validation / test / blind split
- cross-asset checking on BTC / ETH / ADA
- next-bar-open execution
- fee 0.05% per side
- slippage 0.05% per side

It is the first candidate that survives the practical filter search,
but it is still a **candidate**, not a full production-ready universal formula.

## Best Current Candidate

Trade family:
- `cont_up`

Interpretation:
- Only trade **upside 15m range breaks**
- Ignore downside breaks for this candidate

Execution rule:
- If `AcceptanceProb_up >= 0.65`, go **long**
- Entry: next 15m bar open
- Exit: after `32` bars
- 32 bars on 15m = about `8 hours`

## Formula

```text
AcceptanceProb_up = sigmoid(
  -0.2211
  + 0.1108 * z(f15_bar_return_atr)
  + 0.1261 * z(f15_range_expansion)
  + 0.0445 * z(f15_vol_ratio)
  + 0.0773 * z(f1h_pivot_proximity)
  + 0.0651 * z(f1h_poc_proximity)
  + 0.0814 * z(f4h_trend_align)
  + 0.0054 * z(f4h_pivot_proximity)
)
```

where:

```text
z(x) = (x - mean) / std
```

Scaling:

- `f15_bar_return_atr`: mean `1.316762`, std `0.636263`
- `f15_range_expansion`: mean `1.770971`, std `0.703941`
- `f15_vol_ratio`: mean `2.247139`, std `1.330594`
- `f1h_pivot_proximity`: mean `-2.332449`, std `2.493877`
- `f1h_poc_proximity`: mean `-3.390556`, std `2.554504`
- `f4h_trend_align`: mean `0.572689`, std `0.494688`
- `f4h_pivot_proximity`: mean `-6.591957`, std `5.737718`

## Feature Meaning

- `f15_bar_return_atr`
  Event bar directional body strength relative to ATR.

- `f15_range_expansion`
  Event bar total range relative to ATR.

- `f15_vol_ratio`
  Event bar volume relative to recent 15m average volume.

- `f1h_pivot_proximity`
  How close current price is to 1h pivot barrier zone.

- `f1h_poc_proximity`
  How close current price is to 1h rolling volume-dense zone proxy.

- `f4h_trend_align`
  Whether 4h EMA trend aligns with the upside break.

- `f4h_pivot_proximity`
  How close current price is to 4h pivot barrier zone.

## Historical Result Of This Candidate

Aggregate:
- Validation annualized return: `+3.1%`
- Test annualized return: `+3.0%`
- Blind annualized return: `+24.0%`

Per asset:

Validation
- BTC: `-3.3%`
- ETH: `+4.1%`
- ADA: `+8.5%`

Test
- BTC: `+4.2%`
- ETH: `+6.0%`
- ADA: `-1.2%`

Blind
- BTC: `-0.5%`
- ETH: `+17.0%`
- ADA: `+55.7%`

## Honest Read

Why this candidate is interesting:
- It survived validation, test, and blind at the aggregate level.
- It supports the idea that:
  strong 15m upside break + 1h structural location + 4h trend alignment
  is more useful than a pure 15m breakout rule.

Why I am not calling it fully production-ready yet:
- BTC is still slightly negative in some windows.
- Trade count is not very high.
- Performance is not evenly distributed across assets.
- The blind result is strong, but still concentrated in ETH / ADA more than BTC.

## Current Conclusion

If I had to keep exactly one formula right now, this is the best one.

If the standard is:
"safe enough to confidently deploy as a universal live formula for all assets",
then the answer is still:
**not yet**.

The best next step is:
- paper trade this candidate
- add stricter asset-level filters
- test whether adding a 1h/4h rejection confirmation bar improves BTC stability
