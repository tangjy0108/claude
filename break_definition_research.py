"""
Compare different breakout / breakdown definitions across assets.

Definitions:
  1. Range break: close breaks prior rolling high/low.
  2. Structure break: close breaks last confirmed swing high/low.
  3. EMA regime flip: fast EMA crosses slow EMA with aligned price.
"""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from research import BASE_DIR, compute_atr
from breakout_structure_research import ASSETS, COOLDOWN_BARS, POST_WINDOWS, load_asset


REPORT_PATH = os.path.join(BASE_DIR, "break_definition_report.md")
SUMMARY_CSV = os.path.join(BASE_DIR, "break_definition_summary.csv")

MIN_EVENT_COUNT = 60


@dataclass
class DefinitionStats:
    asset: str
    definition: str
    direction: str
    n_events: int
    continuation_hit: dict
    continuation_mean: dict
    failure_hit: dict


def add_forward_returns(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    for horizon in POST_WINDOWS:
        data[f"fwd_ret_{horizon}"] = data["close"].shift(-horizon) / data["close"] - 1.0
    return data


def apply_cooldown(flags_up: pd.Series, flags_dn: pd.Series) -> pd.DataFrame:
    rows = []
    last_idx = -10**9
    last_dir = None
    for i, ts in enumerate(flags_up.index):
        direction = None
        up = bool(flags_up.iat[i])
        dn = bool(flags_dn.iat[i])
        if up and not dn:
            direction = "up"
        elif dn and not up:
            direction = "down"
        elif up and dn:
            direction = "up"
        if direction is None:
            continue
        if i - last_idx < COOLDOWN_BARS and direction == last_dir:
            continue
        rows.append({"bar": i, "timestamp": ts, "direction": direction})
        last_idx = i
        last_dir = direction
    return pd.DataFrame(rows)


def range_break_events(df: pd.DataFrame, lookback: int = 20, atr_mult: float = 0.25) -> pd.DataFrame:
    atr = compute_atr(df, 14)
    prev_high = df["high"].shift(1).rolling(lookback, min_periods=lookback).max()
    prev_low = df["low"].shift(1).rolling(lookback, min_periods=lookback).min()
    up = (df["close"] - prev_high) / (atr + 1e-9) > atr_mult
    dn = (prev_low - df["close"]) / (atr + 1e-9) > atr_mult
    return apply_cooldown(up.fillna(False), dn.fillna(False))


def find_pivots_causal(df: pd.DataFrame, lookback: int = 10) -> tuple[np.ndarray, np.ndarray]:
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    n = len(df)
    sh = np.full(n, np.nan)
    sl = np.full(n, np.nan)
    for pb in range(lookback, n - lookback):
        if highs[pb] == highs[pb - lookback: pb + lookback + 1].max():
            sh[pb] = highs[pb]
        if lows[pb] == lows[pb - lookback: pb + lookback + 1].min():
            sl[pb] = lows[pb]
    return sh, sl


def structure_break_events(df: pd.DataFrame, lookback: int = 10, atr_mult: float = 0.10) -> pd.DataFrame:
    atr = compute_atr(df, 14).to_numpy()
    close = df["close"].to_numpy()
    sh, sl = find_pivots_causal(df, lookback)
    up = np.zeros(len(df), dtype=bool)
    dn = np.zeros(len(df), dtype=bool)

    last_sh = np.nan
    last_sl = np.nan
    for i in range(2 * lookback, len(df)):
        confirmed = i - lookback
        if confirmed >= 0 and not np.isnan(sh[confirmed]):
            last_sh = sh[confirmed]
        if confirmed >= 0 and not np.isnan(sl[confirmed]):
            last_sl = sl[confirmed]

        if not np.isnan(last_sh) and (close[i] - last_sh) / (atr[i] + 1e-9) > atr_mult:
            up[i] = True
        if not np.isnan(last_sl) and (last_sl - close[i]) / (atr[i] + 1e-9) > atr_mult:
            dn[i] = True

    return apply_cooldown(pd.Series(up, index=df.index), pd.Series(dn, index=df.index))


def ema_flip_events(df: pd.DataFrame, fast: int = 20, slow: int = 50) -> pd.DataFrame:
    close = df["close"]
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    fast_slope = ema_fast.diff(4)
    slow_slope = ema_slow.diff(4)

    up = (
        (ema_fast > ema_slow)
        & (ema_fast.shift(1) <= ema_slow.shift(1))
        & (close > ema_fast)
        & (fast_slope > 0)
        & (slow_slope > 0)
    )
    dn = (
        (ema_fast < ema_slow)
        & (ema_fast.shift(1) >= ema_slow.shift(1))
        & (close < ema_fast)
        & (fast_slope < 0)
        & (slow_slope < 0)
    )
    return apply_cooldown(up.fillna(False), dn.fillna(False))


def summarize_definition(
    asset: str,
    definition: str,
    data: pd.DataFrame,
    events: pd.DataFrame,
    direction: str,
) -> DefinitionStats | None:
    sub = events[events["direction"] == direction].copy()
    if len(sub) < MIN_EVENT_COUNT:
        return None

    frame = data.iloc[sub["bar"].to_numpy()].copy()
    sign = 1 if direction == "up" else -1
    continuation_hit = {}
    continuation_mean = {}
    failure_hit = {}

    for horizon in POST_WINDOWS:
        fwd = frame[f"fwd_ret_{horizon}"].dropna()
        if len(fwd) == 0:
            continuation_hit[horizon] = np.nan
            continuation_mean[horizon] = np.nan
            failure_hit[horizon] = np.nan
            continue
        signed = sign * fwd
        continuation_hit[horizon] = float((signed > 0).mean() * 100.0)
        continuation_mean[horizon] = float(signed.mean() * 100.0)
        failure_hit[horizon] = float((signed < -0.0025).mean() * 100.0)

    return DefinitionStats(
        asset=asset,
        definition=definition,
        direction=direction,
        n_events=len(sub),
        continuation_hit=continuation_hit,
        continuation_mean=continuation_mean,
        failure_hit=failure_hit,
    )


def interpret_pattern(values: list[float]) -> str:
    if all(v >= 55 for v in values):
        return "continuation"
    if all(v <= 45 for v in values):
        return "reversal"
    if all(v < 50 for v in values):
        return "weak_continuation"
    return "mixed"


def write_report(stats_all: list[DefinitionStats]) -> None:
    rows = []
    for s in stats_all:
        row = {
            "asset": s.asset,
            "definition": s.definition,
            "direction": s.direction,
            "n_events": s.n_events,
        }
        for h in POST_WINDOWS:
            row[f"cont_hit_{h}"] = s.continuation_hit[h]
            row[f"cont_mean_{h}"] = s.continuation_mean[h]
            row[f"fail_hit_{h}"] = s.failure_hit[h]
        rows.append(row)
    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False)

    lines = [
        "# Break Definition Comparison",
        "",
        "Generated: 2026-03-13",
        "",
        "## Compared Definitions",
        "",
        "- `range_break`: close breaks prior 20-bar high/low by 0.25 ATR",
        "- `structure_break`: close breaks last confirmed swing high/low by 0.10 ATR",
        "- `ema_flip`: 20 EMA / 50 EMA regime crossover with aligned price and slope",
        "",
        "## Cross-Asset Comparison",
        "",
    ]

    definitions = sorted({s.definition for s in stats_all})
    for definition in definitions:
        lines.extend(["", f"## {definition}", ""])
        for direction in ("up", "down"):
            subset = [s for s in stats_all if s.definition == definition and s.direction == direction]
            if not subset:
                continue
            lines.append(f"### {direction}")
            lines.append("")
            lines.append("- Event counts: " + ", ".join(f"{s.asset} {s.n_events}" for s in subset))
            for horizon in POST_WINDOWS:
                vals = [s.continuation_hit[horizon] for s in subset if pd.notna(s.continuation_hit[horizon])]
                if len(vals) != len(subset):
                    continue
                label = interpret_pattern(vals)
                detail = ", ".join(f"{s.asset} {s.continuation_hit[horizon]:.1f}%" for s in subset)
                lines.append(f"- {horizon} bars: `{label}` ({detail})")
            lines.append("")

    lines.extend(["## Best Candidates", ""])
    for direction in ("up", "down"):
        best = []
        for definition in definitions:
            subset = [s for s in stats_all if s.definition == definition and s.direction == direction]
            if not subset:
                continue
            vals = [s.continuation_hit[8] for s in subset if pd.notna(s.continuation_hit[8])]
            if len(vals) != len(subset):
                continue
            score = float(np.mean([abs(v - 50.0) for v in vals]))
            best.append((definition, score, vals))
        if best:
            best.sort(key=lambda x: x[1], reverse=True)
            winner = best[0]
            lines.append(
                f"- {direction}: `{winner[0]}` has the strongest average deviation from random at 8 bars "
                f"({winner[1]:.2f} points from 50 on average)."
            )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "- This report answers `break of what?` by comparing range, structure, and EMA-regime definitions.",
        "- The best next step is not to assume one definition is correct, but to keep the one that shows the most stable post-event behavior across assets.",
        "- `break_definition_summary.csv` stores the raw continuation / failure table for the next failed-vs-successful study.",
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    stats_all: list[DefinitionStats] = []
    definitions = {
        "range_break": range_break_events,
        "structure_break": structure_break_events,
        "ema_flip": ema_flip_events,
    }

    print("=" * 70)
    print("Break Definition Comparison")
    print("=" * 70)

    for asset, filename in ASSETS.items():
        df = add_forward_returns(load_asset(os.path.join(BASE_DIR, filename)))
        print(f"[{asset}] rows={len(df):,}")

        for name, fn in definitions.items():
            events = fn(df)
            counts = events["direction"].value_counts().to_dict() if len(events) else {}
            print(f"  {name}: total={len(events)} up={counts.get('up', 0)} down={counts.get('down', 0)}")
            for direction in ("up", "down"):
                stats = summarize_definition(asset, name, df, events, direction)
                if stats is not None:
                    stats_all.append(stats)

    write_report(stats_all)
    print(f"[REPORT] {REPORT_PATH}")
    print(f"[CSV]    {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
