"""
Cross-asset breakout / breakdown structure research.

Goal:
  1. Study what market structure tends to appear before upside/downside breaks.
  2. If pre-event structure is not stable across assets, study post-event behavior.

Assets:
  BTC, ETH, ADA 15m OHLCV
"""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from research import BASE_DIR, CHARTS_DIR, compute_adx, compute_atr, compute_rsi


EVENT_LOOKBACK = 20
COOLDOWN_BARS = 8
BREAK_ATR_MULT = 0.25
PRE_WINDOWS = (4, 8, 16, 32)
POST_WINDOWS = (4, 8, 16, 32)
MIN_EVENT_COUNT = 80

ASSETS = {
    "BTC": "btc_15min.csv",
    "ETH": "eth_15min.csv",
    "ADA": "ada_15min.csv",
}

REPORT_PATH = os.path.join(BASE_DIR, "breakout_structure_report.md")
SUMMARY_CSV = os.path.join(BASE_DIR, "breakout_structure_summary.csv")


@dataclass
class EventStats:
    asset: str
    direction: str
    n_events: int
    feature_percentiles: dict
    continuation_hit: dict
    continuation_mean: dict
    failure_hit: dict


def load_asset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index().dropna().copy()
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    close = data["close"]
    high = data["high"]
    low = data["low"]
    volume = data["volume"]

    atr = compute_atr(data, 14)
    adx, plus_di, minus_di = compute_adx(data, 14)
    rsi = compute_rsi(close, 14)

    prev_high = high.shift(1).rolling(EVENT_LOOKBACK, min_periods=EVENT_LOOKBACK).max()
    prev_low = low.shift(1).rolling(EVENT_LOOKBACK, min_periods=EVENT_LOOKBACK).min()
    prev_range = prev_high - prev_low
    range_width_pct = prev_range / (close.shift(1) + 1e-9)

    realized_vol_8 = close.pct_change().rolling(8).std()
    realized_vol_32 = close.pct_change().rolling(32).std()
    volume_ma_20 = volume.rolling(20, min_periods=20).mean()

    data["atr"] = atr
    data["atr_pct"] = atr / (close + 1e-9)
    data["atr_ratio_8"] = atr / (atr.rolling(8, min_periods=8).mean() + 1e-9)
    data["range_width_pct"] = range_width_pct
    data["compression_32"] = range_width_pct / (range_width_pct.rolling(32, min_periods=32).mean() + 1e-9)
    data["adx"] = adx
    data["di_spread"] = plus_di - minus_di
    data["rsi"] = rsi
    data["vol_ratio"] = volume / (volume_ma_20 + 1e-9)
    data["rv_ratio"] = realized_vol_8 / (realized_vol_32 + 1e-9)
    data["ret_4"] = close.pct_change(4)
    data["ret_8"] = close.pct_change(8)
    data["ret_16"] = close.pct_change(16)
    data["drift_vs_atr_8"] = (close - close.shift(8)) / (atr * np.sqrt(8) + 1e-9)
    data["close_loc"] = (close - prev_low) / (prev_range + 1e-9)
    data["break_dist_up_atr"] = (close - prev_high) / (atr + 1e-9)
    data["break_dist_dn_atr"] = (prev_low - close) / (atr + 1e-9)

    for horizon in POST_WINDOWS:
        data[f"fwd_ret_{horizon}"] = close.shift(-horizon) / close - 1.0

    return data


def detect_events(data: pd.DataFrame) -> pd.DataFrame:
    eligible = (
        data["break_dist_up_atr"].notna()
        & data["break_dist_dn_atr"].notna()
        & data["compression_32"].notna()
        & data["rv_ratio"].notna()
        & data["vol_ratio"].notna()
    )
    raw_up = eligible & (data["break_dist_up_atr"] > BREAK_ATR_MULT)
    raw_dn = eligible & (data["break_dist_dn_atr"] > BREAK_ATR_MULT)

    rows = []
    last_idx = -10**9
    last_dir = None
    for i, ts in enumerate(data.index):
        direction = None
        if raw_up.iat[i] and not raw_dn.iat[i]:
            direction = "up"
        elif raw_dn.iat[i] and not raw_up.iat[i]:
            direction = "down"
        elif raw_up.iat[i] and raw_dn.iat[i]:
            # Keep the stronger break if both are true.
            direction = "up" if data["break_dist_up_atr"].iat[i] >= data["break_dist_dn_atr"].iat[i] else "down"

        if direction is None:
            continue
        if i - last_idx < COOLDOWN_BARS and direction == last_dir:
            continue

        rows.append({"bar": i, "timestamp": ts, "direction": direction})
        last_idx = i
        last_dir = direction

    return pd.DataFrame(rows)


def percentile_of_series(series: pd.Series, values: pd.Series) -> float:
    s = series.replace([np.inf, -np.inf], np.nan).dropna()
    v = values.replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < 50 or len(v) == 0:
        return np.nan
    return float((v.apply(lambda x: (s <= x).mean())).mean() * 100.0)


def summarize_direction(asset: str, data: pd.DataFrame, events: pd.DataFrame, direction: str) -> EventStats | None:
    sub = events[events["direction"] == direction].copy()
    if len(sub) < MIN_EVENT_COUNT:
        return None

    event_idx = sub["bar"].to_numpy()
    event_frame = data.iloc[event_idx].copy()

    feature_cols = [
        "compression_32",
        "range_width_pct",
        "atr_pct",
        "atr_ratio_8",
        "adx",
        "di_spread",
        "rsi",
        "vol_ratio",
        "rv_ratio",
        "ret_4",
        "ret_8",
        "ret_16",
        "drift_vs_atr_8",
        "close_loc",
        "break_dist_up_atr" if direction == "up" else "break_dist_dn_atr",
    ]

    feature_percentiles = {}
    for col in feature_cols:
        feature_percentiles[col] = percentile_of_series(data[col], event_frame[col])

    continuation_hit = {}
    continuation_mean = {}
    failure_hit = {}
    sign = 1 if direction == "up" else -1

    for horizon in POST_WINDOWS:
        fwd = event_frame[f"fwd_ret_{horizon}"].dropna()
        if len(fwd) == 0:
            continuation_hit[horizon] = np.nan
            continuation_mean[horizon] = np.nan
            failure_hit[horizon] = np.nan
            continue
        signed = sign * fwd
        continuation_hit[horizon] = float((signed > 0).mean() * 100.0)
        continuation_mean[horizon] = float(signed.mean() * 100.0)
        failure_hit[horizon] = float((signed < -0.0025).mean() * 100.0)

    return EventStats(
        asset=asset,
        direction=direction,
        n_events=len(sub),
        feature_percentiles=feature_percentiles,
        continuation_hit=continuation_hit,
        continuation_mean=continuation_mean,
        failure_hit=failure_hit,
    )


def common_features(stats_list: list[EventStats]) -> list[tuple[str, float]]:
    if not stats_list:
        return []
    feature_names = list(stats_list[0].feature_percentiles.keys())
    common = []
    for feature in feature_names:
        vals = [s.feature_percentiles.get(feature, np.nan) for s in stats_list]
        vals = [v for v in vals if pd.notna(v)]
        if len(vals) != len(stats_list):
            continue
        if all(v >= 60 for v in vals) or all(v <= 40 for v in vals):
            common.append((feature, float(np.mean(vals))))
    common.sort(key=lambda x: abs(x[1] - 50), reverse=True)
    return common


def filtered_common_features(stats_list: list[EventStats], features: list[str]) -> list[tuple[str, float]]:
    if not stats_list:
        return []
    common = []
    for feature in features:
        vals = [s.feature_percentiles.get(feature, np.nan) for s in stats_list]
        vals = [v for v in vals if pd.notna(v)]
        if len(vals) != len(stats_list):
            continue
        if all(v >= 60 for v in vals) or all(v <= 40 for v in vals):
            common.append((feature, float(np.mean(vals))))
    common.sort(key=lambda x: abs(x[1] - 50), reverse=True)
    return common


def continuation_consistency(stats_list: list[EventStats], horizon: int) -> str:
    vals = [s.continuation_hit.get(horizon, np.nan) for s in stats_list]
    vals = [v for v in vals if pd.notna(v)]
    if len(vals) != len(stats_list):
        return "insufficient"
    if all(v >= 55 for v in vals):
        return "continuation"
    if all(v <= 45 for v in vals):
        return "reversal"
    return "mixed"


def write_report(asset_stats: list[EventStats]) -> None:
    by_dir = {
        "up": [s for s in asset_stats if s.direction == "up"],
        "down": [s for s in asset_stats if s.direction == "down"],
    }

    rows = []
    for s in asset_stats:
        row = {
            "asset": s.asset,
            "direction": s.direction,
            "n_events": s.n_events,
        }
        for k, v in s.feature_percentiles.items():
            row[f"pct_{k}"] = v
        for h, v in s.continuation_hit.items():
            row[f"cont_hit_{h}"] = v
        for h, v in s.continuation_mean.items():
            row[f"cont_mean_{h}"] = v
        for h, v in s.failure_hit.items():
            row[f"fail_hit_{h}"] = v
        rows.append(row)
    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False)

    lines = [
        "# Breakout / Breakdown Structure Research",
        "",
        "Generated: 2026-03-13",
        "",
        "## Setup",
        "",
        f"- Assets: {', '.join(ASSETS.keys())}",
        f"- Event definition: close breaks prior {EVENT_LOOKBACK}-bar high/low by more than {BREAK_ATR_MULT:.2f} ATR",
        f"- Cooldown: {COOLDOWN_BARS} bars",
        f"- Focus: pre-event structure first, post-event behavior second",
        "",
        "## Asset Event Counts",
        "",
    ]

    for s in asset_stats:
        lines.append(f"- {s.asset} {s.direction}: {s.n_events} events")

    for direction, label in [("up", "Upside Breakouts"), ("down", "Downside Breakdowns")]:
        stats_list = by_dir[direction]
        lines.extend(["", f"## {label}", ""])
        common = common_features(stats_list)
        structural_common = filtered_common_features(
            stats_list,
            [
                "compression_32",
                "range_width_pct",
                "atr_pct",
                "atr_ratio_8",
                "adx",
                "vol_ratio",
                "rv_ratio",
            ],
        )
        if common:
            lines.append("### Common Pre-Event Features")
            lines.append("")
            for feature, avg_pct in common[:8]:
                stance = "elevated" if avg_pct > 50 else "depressed"
                lines.append(f"- `{feature}` is consistently {stance} before {direction} events (avg percentile {avg_pct:.1f}).")
        else:
            lines.append("### Common Pre-Event Features")
            lines.append("")
            lines.append(f"- No strong cross-asset pre-event feature cluster survived the commonality filter for {direction} events.")

        lines.extend(["", "### Less-Trivial Structural Features", ""])
        if structural_common:
            for feature, avg_pct in structural_common:
                stance = "elevated" if avg_pct > 50 else "depressed"
                lines.append(f"- `{feature}` is consistently {stance} across assets before {direction} events (avg percentile {avg_pct:.1f}).")
        else:
            lines.append(f"- No cross-asset structural feature was consistently extreme before {direction} events once direct break/momentum proxies were excluded.")

        lines.extend(["", "### Post-Event Consistency", ""])
        for horizon in POST_WINDOWS:
            tag = continuation_consistency(stats_list, horizon)
            vals = ", ".join(f"{s.asset} {s.continuation_hit[horizon]:.1f}%" for s in stats_list)
            lines.append(f"- {horizon} bars: `{tag}` ({vals})")

        lines.extend(["", "### Per-Asset Notes", ""])
        for s in stats_list:
            top_feats = sorted(
                s.feature_percentiles.items(),
                key=lambda kv: abs(kv[1] - 50) if pd.notna(kv[1]) else -1,
                reverse=True,
            )[:5]
            feat_text = ", ".join(f"{k}={v:.1f}pct" for k, v in top_feats if pd.notna(v))
            post_text = ", ".join(
                f"{h}b cont {s.continuation_hit[h]:.1f}% / mean {s.continuation_mean[h]:.3f}%"
                for h in POST_WINDOWS
            )
            lines.append(f"- {s.asset}: {feat_text}. {post_text}.")

    lines.extend([
        "",
        "## Interpretation",
        "",
        "- If common pre-event features exist across BTC, ETH, and ADA, they are better candidates for a transferable structure-based strategy.",
        "- If pre-event commonality is weak but post-event behavior is consistent, the better strategy angle may be reaction after the break rather than prediction before it.",
        "- `breakout_structure_summary.csv` contains the raw percentile and continuation tables for follow-up modeling.",
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    stats_all: list[EventStats] = []

    print("=" * 70)
    print("Breakout / Breakdown Structure Research")
    print("=" * 70)

    for asset, filename in ASSETS.items():
        path = os.path.join(BASE_DIR, filename)
        df = load_asset(path)
        data = add_features(df)
        events = detect_events(data)
        print(f"[{asset}] rows={len(data):,} events={len(events):,}")

        for direction in ("up", "down"):
            stats = summarize_direction(asset, data, events, direction)
            if stats is None:
                print(f"  {direction}: insufficient events")
                continue
            stats_all.append(stats)
            print(
                f"  {direction}: n={stats.n_events} | "
                f"4b cont={stats.continuation_hit[4]:.1f}% | "
                f"16b cont={stats.continuation_hit[16]:.1f}%"
            )

    if not stats_all:
        raise RuntimeError("No event statistics generated.")

    write_report(stats_all)
    print(f"[REPORT] {REPORT_PATH}")
    print(f"[CSV]    {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
