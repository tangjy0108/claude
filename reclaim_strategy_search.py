"""
Search failed-break reclaim strategies.

Strategy families:
  - spring_long: failed downside break, reclaim back above broken level, go long
  - upthrust_short: failed upside break, reclaim back below broken level, go short
"""

import os

import numpy as np
import pandas as pd

from research import BASE_DIR, compute_atr
from breakout_structure_research import ASSETS, load_asset
from break_definition_research import range_break_events
from htf_context_research import resample_ohlcv, find_pivots, rolling_poc_proxy
from tradable_formula_search import (
    FEE_RATE,
    SLIP_RATE,
    TRAIN_END,
    VAL_END,
    TEST_END,
    compute_metrics,
)


REPORT_PATH = os.path.join(BASE_DIR, "reclaim_strategy_report.md")
RESULTS_CSV = os.path.join(BASE_DIR, "reclaim_strategy_candidates.csv")


def add_splits(ts: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(
            ts <= TRAIN_END,
            "train",
            np.where(ts <= VAL_END, "val", np.where(ts <= TEST_END, "test", "blind")),
        ),
        index=ts.index,
    )


def resample_context(df_15m: pd.DataFrame, rule: str) -> pd.DataFrame:
    htf = resample_ohlcv(df_15m, rule)
    htf["ema20"] = htf["close"].ewm(span=20, adjust=False).mean()
    htf["ema50"] = htf["close"].ewm(span=50, adjust=False).mean()
    ph, pl = find_pivots(htf, 3)
    last_ph = np.full(len(htf), np.nan)
    last_pl = np.full(len(htf), np.nan)
    cur_h = np.nan
    cur_l = np.nan
    for i in range(len(htf)):
        confirmed = i - 3
        if confirmed >= 0 and not np.isnan(ph[confirmed]):
            cur_h = ph[confirmed]
        if confirmed >= 0 and not np.isnan(pl[confirmed]):
            cur_l = pl[confirmed]
        last_ph[i] = cur_h
        last_pl[i] = cur_l
    htf["last_pivot_high"] = last_ph
    htf["last_pivot_low"] = last_pl
    htf["poc_proxy"] = rolling_poc_proxy(htf)
    cols = ["ema20", "ema50", "last_pivot_high", "last_pivot_low", "poc_proxy"]
    return htf[cols].copy()


def align_context(df_15m: pd.DataFrame, htf: pd.DataFrame, prefix: str) -> pd.DataFrame:
    left = df_15m.reset_index()
    right = htf.reset_index()
    left = left.rename(columns={left.columns[0]: "timestamp"})
    right = right.rename(columns={right.columns[0]: "htf_timestamp"})
    merged = pd.merge_asof(
        left.sort_values("timestamp"),
        right.sort_values("htf_timestamp"),
        left_on="timestamp",
        right_on="htf_timestamp",
        direction="backward",
    ).set_index("timestamp")
    return merged.rename(columns={c: f"{prefix}_{c}" for c in htf.columns})


def build_frame(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    atr = compute_atr(data, 14)
    prev_high = data["high"].shift(1).rolling(20, min_periods=20).max()
    prev_low = data["low"].shift(1).rolling(20, min_periods=20).min()
    data["atr_px"] = atr
    data["prev_high_15m"] = prev_high
    data["prev_low_15m"] = prev_low

    ctx_1h = resample_context(df, "1h")
    ctx_4h = resample_context(df, "4h")
    data = align_context(data, ctx_1h, "1h")
    data = align_context(data, ctx_4h, "4h")
    return data


def build_event_table(asset: str, data: pd.DataFrame) -> pd.DataFrame:
    events = range_break_events(data)
    close = data["close"].to_numpy()
    atr = data["atr_px"].to_numpy()
    rows = []
    for row in events.itertuples():
        i = int(row.bar)
        if i + 5 >= len(data):
            continue
        direction = row.direction
        event = data.iloc[i]
        if direction == "up":
            level = event["prev_high_15m"]
            trend_1h = float(event["1h_ema20"] < event["1h_ema50"])
            trend_4h = float(event["4h_ema20"] < event["4h_ema50"])
            dist_pivot_1h = abs((event["1h_last_pivot_high"] - event["close"]) / (event["atr_px"] + 1e-9))
            dist_poc_1h = abs((event["close"] - event["1h_poc_proxy"]) / (event["atr_px"] + 1e-9))
        else:
            level = event["prev_low_15m"]
            trend_1h = float(event["1h_ema20"] > event["1h_ema50"])
            trend_4h = float(event["4h_ema20"] > event["4h_ema50"])
            dist_pivot_1h = abs((event["close"] - event["1h_last_pivot_low"]) / (event["atr_px"] + 1e-9))
            dist_poc_1h = abs((event["close"] - event["1h_poc_proxy"]) / (event["atr_px"] + 1e-9))

        base = {
            "asset": asset,
            "timestamp": row.timestamp,
            "bar": i,
            "direction": direction,
            "level": level,
            "trend_align_1h": trend_1h,
            "trend_align_4h": trend_4h,
            "dist_pivot_1h": dist_pivot_1h,
            "dist_poc_1h": dist_poc_1h,
        }

        for window in (1, 2, 4):
            for margin in (0.0, 0.1):
                key = f"confirm_w{window}_m{int(margin*10):02d}"
                confirm_bar = np.nan
                for j in range(i + 1, min(i + 1 + window, len(data))):
                    if direction == "down":
                        if close[j] >= level + margin * atr[j]:
                            confirm_bar = j
                            break
                    else:
                        if close[j] <= level - margin * atr[j]:
                            confirm_bar = j
                            break
                base[key] = confirm_bar
        rows.append(base)
    out = pd.DataFrame(rows)
    out["split"] = add_splits(pd.to_datetime(out["timestamp"]))
    return out


def backtest_asset(
    raw_df: pd.DataFrame,
    event_table: pd.DataFrame,
    split_name: str,
    mode: str,
    confirm_key: str,
    htf_filter: str,
    zone_filter: str,
    zone_dist: float,
    hold_bars: int,
) -> dict:
    rows = event_table[event_table["split"] == split_name].copy()
    if mode == "spring_long":
        rows = rows[rows["direction"] == "down"]
        direction = 1
    else:
        rows = rows[rows["direction"] == "up"]
        direction = -1

    rows = rows[pd.notna(rows[confirm_key])].copy()
    if htf_filter == "4h_align":
        rows = rows[rows["trend_align_4h"] == 1.0]
    elif htf_filter == "1h4h_align":
        rows = rows[(rows["trend_align_1h"] == 1.0) & (rows["trend_align_4h"] == 1.0)]

    if zone_filter == "1h_pivot":
        rows = rows[rows["dist_pivot_1h"] <= zone_dist]
    elif zone_filter == "1h_poc":
        rows = rows[rows["dist_poc_1h"] <= zone_dist]
    elif zone_filter == "1h_either":
        rows = rows[(rows["dist_pivot_1h"] <= zone_dist) | (rows["dist_poc_1h"] <= zone_dist)]

    rows = rows.sort_values("timestamp")
    opens = raw_df["open"].to_numpy()
    trades = []
    busy_until = -1

    for row in rows.itertuples():
        confirm_bar = int(getattr(row, confirm_key))
        entry_idx = confirm_bar + 1
        exit_idx = entry_idx + hold_bars
        if entry_idx <= busy_until or exit_idx >= len(raw_df):
            continue
        raw_entry = opens[entry_idx]
        raw_exit = opens[exit_idx]
        if raw_entry <= 0 or raw_exit <= 0:
            continue
        entry = raw_entry * (1.0 + direction * SLIP_RATE)
        exitp = raw_exit * (1.0 - direction * SLIP_RATE)
        ret = direction * ((exitp - entry) / entry) - 2.0 * FEE_RATE
        trades.append({"ret": ret})
        busy_until = exit_idx

    if split_name == "train":
        start = raw_df.index.min()
        end = min(TRAIN_END, raw_df.index.max())
    elif split_name == "val":
        start = max(pd.Timestamp("2022-01-01"), raw_df.index.min())
        end = min(VAL_END, raw_df.index.max())
    elif split_name == "test":
        start = max(pd.Timestamp("2024-01-01"), raw_df.index.min())
        end = min(TEST_END, raw_df.index.max())
    else:
        start = max(pd.Timestamp("2025-01-01"), raw_df.index.min())
        end = raw_df.index.max()
    return compute_metrics(trades, start, end)


def aggregate_split(raw_map: dict, event_map: dict, split_name: str, mode: str, confirm_key: str, htf_filter: str, zone_filter: str, zone_dist: float, hold_bars: int) -> dict:
    asset_metrics = {}
    for asset in ASSETS:
        asset_metrics[asset] = backtest_asset(raw_map[asset], event_map[asset], split_name, mode, confirm_key, htf_filter, zone_filter, zone_dist, hold_bars)
    mean_metrics = {}
    for key in ["n_trades", "total_return", "ann_return", "max_dd", "win_rate", "avg_trade", "profit_factor", "trade_sharpe"]:
        vals = [m[key] for m in asset_metrics.values()]
        finite = [v for v in vals if np.isfinite(v)]
        mean_metrics[key] = float(np.mean(finite)) if finite else float("nan")
    mean_metrics["min_asset_ann_return"] = float(min(m["ann_return"] for m in asset_metrics.values()))
    mean_metrics["min_asset_trades"] = int(min(m["n_trades"] for m in asset_metrics.values()))
    mean_metrics["per_asset"] = asset_metrics
    return mean_metrics


def candidate_score(m: dict) -> float:
    return (
        m["ann_return"] * 1.5
        + m["trade_sharpe"] * 0.25
        + m["avg_trade"] * 40.0
        + m["win_rate"] * 0.20
        + m["min_asset_ann_return"] * 0.75
    )


def main() -> None:
    print("=" * 70)
    print("Reclaim Strategy Search")
    print("=" * 70)

    raw_map = {}
    event_map = {}
    for asset, filename in ASSETS.items():
        raw = load_asset(os.path.join(BASE_DIR, filename))
        raw_map[asset] = raw
        frame = build_frame(raw)
        event_map[asset] = build_event_table(asset, frame)
        print(f"[{asset}] events={len(event_map[asset]):,}")

    modes = ["spring_long", "upthrust_short"]
    confirm_keys = [f"confirm_w{w}_m{m}" for w in (1, 2, 4) for m in ("00", "01")]
    htf_filters = ["none", "4h_align", "1h4h_align"]
    zone_filters = ["none", "1h_pivot", "1h_poc", "1h_either"]
    zone_dists = [1.0, 1.5]
    holds = [4, 8, 12, 16, 24]

    rows = []
    for mode in modes:
        for ck in confirm_keys:
            for htf_filter in htf_filters:
                for zone_filter in zone_filters:
                    if zone_filter == "none":
                        dist_grid = [0.0]
                    else:
                        dist_grid = zone_dists
                    for zone_dist in dist_grid:
                        for hold in holds:
                            val_m = aggregate_split(raw_map, event_map, "val", mode, ck, htf_filter, zone_filter, zone_dist, hold)
                            test_m = aggregate_split(raw_map, event_map, "test", mode, ck, htf_filter, zone_filter, zone_dist, hold)
                            blind_m = aggregate_split(raw_map, event_map, "blind", mode, ck, htf_filter, zone_filter, zone_dist, hold)
                            rows.append({
                                "mode": mode,
                                "confirm_key": ck,
                                "htf_filter": htf_filter,
                                "zone_filter": zone_filter,
                                "zone_dist": zone_dist,
                                "hold_bars": hold,
                                "val_score": candidate_score(val_m),
                                "val_ann_return": val_m["ann_return"],
                                "val_avg_trade": val_m["avg_trade"],
                                "val_win_rate": val_m["win_rate"],
                                "val_min_asset_ann": val_m["min_asset_ann_return"],
                                "val_min_asset_trades": val_m["min_asset_trades"],
                                "test_ann_return": test_m["ann_return"],
                                "test_avg_trade": test_m["avg_trade"],
                                "test_win_rate": test_m["win_rate"],
                                "test_min_asset_ann": test_m["min_asset_ann_return"],
                                "blind_ann_return": blind_m["ann_return"],
                                "blind_avg_trade": blind_m["avg_trade"],
                                "blind_win_rate": blind_m["win_rate"],
                                "blind_min_asset_ann": blind_m["min_asset_ann_return"],
                            })

    results = pd.DataFrame(rows).sort_values("val_score", ascending=False).reset_index(drop=True)
    results.to_csv(RESULTS_CSV, index=False)

    survivors = results[
        (results["val_ann_return"] > 0.0)
        & (results["test_ann_return"] > 0.0)
        & (results["blind_ann_return"] > 0.0)
        & (results["val_avg_trade"] > 0.0002)
        & (results["test_avg_trade"] > 0.0001)
        & (results["blind_avg_trade"] > 0.0001)
        & (results["val_min_asset_ann"] > -0.10)
        & (results["test_min_asset_ann"] > -0.15)
        & (results["blind_min_asset_ann"] > -0.15)
    ].copy()

    lines = [
        "# Reclaim Strategy Search",
        "",
        "Generated: 2026-03-16",
        "",
        "This search tests confirmed failed-break reclaim strategies after costs.",
        "",
        "## Top Validation Candidates",
        "",
    ]
    for row in results.head(12).itertuples():
        lines.append(
            f"- {row.mode} | {row.confirm_key} | {row.htf_filter} | {row.zone_filter} {row.zone_dist} | "
            f"hold {int(row.hold_bars)} | val {row.val_ann_return:.1%} | test {row.test_ann_return:.1%} | blind {row.blind_ann_return:.1%}"
        )

    lines.extend(["", "## Survivors", ""])
    if len(survivors) == 0:
        lines.append("- No reclaim rule passed the practical filters.")
    else:
        for row in survivors.head(12).itertuples():
            lines.append(
                f"- {row.mode} | {row.confirm_key} | {row.htf_filter} | {row.zone_filter} {row.zone_dist} | "
                f"hold {int(row.hold_bars)} | val {row.val_ann_return:.1%} | test {row.test_ann_return:.1%} | blind {row.blind_ann_return:.1%}"
            )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[REPORT] {REPORT_PATH}")
    print(f"[CSV]    {RESULTS_CSV}")
    print(f"[SURVIVORS] {len(survivors)}")


if __name__ == "__main__":
    main()
