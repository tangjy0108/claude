"""
Search interpretable value-reversion strategies.

Core idea:
  Price stretches away from a higher-timeframe value proxy,
  15m prints a rejection bar,
  then price reverts toward value.

Strategy families:
  - vr_long: stretched below value, bullish rejection, long back to value
  - vr_short: stretched above value, bearish rejection, short back to value
"""

import os

import numpy as np
import pandas as pd

from research import BASE_DIR, compute_atr
from breakout_structure_research import ASSETS, load_asset
from htf_context_research import resample_ohlcv, find_pivots, rolling_poc_proxy
from tradable_formula_search import FEE_RATE, SLIP_RATE, TRAIN_END, VAL_END, TEST_END, compute_metrics


REPORT_PATH = os.path.join(BASE_DIR, "value_reversion_strategy_report.md")
RESULTS_CSV = os.path.join(BASE_DIR, "value_reversion_strategy_candidates.csv")


def add_splits(ts: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(
            ts <= TRAIN_END,
            "train",
            np.where(ts <= VAL_END, "val", np.where(ts <= TEST_END, "test", "blind")),
        ),
        index=ts.index,
    )


def build_htf_context(df_15m: pd.DataFrame, rule: str) -> pd.DataFrame:
    htf = resample_ohlcv(df_15m, rule)
    htf["ema20"] = htf["close"].ewm(span=20, adjust=False).mean()
    htf["ema50"] = htf["close"].ewm(span=50, adjust=False).mean()
    htf["poc_proxy"] = rolling_poc_proxy(htf)
    htf["range_high"] = htf["high"].shift(1).rolling(20, min_periods=20).max()
    htf["range_low"] = htf["low"].shift(1).rolling(20, min_periods=20).min()
    htf["range_mid"] = 0.5 * (htf["range_high"] + htf["range_low"])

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
    cols = ["ema20", "ema50", "poc_proxy", "range_mid", "last_pivot_high", "last_pivot_low"]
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
    ren = {c: f"{prefix}_{c}" for c in htf.columns}
    return merged.rename(columns=ren)


def build_frame(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    atr = compute_atr(data, 14)
    bar_range = (data["high"] - data["low"]).replace(0, np.nan)
    data["atr_px"] = atr
    data["bar_range"] = bar_range
    data["body_atr"] = (data["close"] - data["open"]) / (atr + 1e-9)
    data["lower_wick_frac"] = (np.minimum(data["open"], data["close"]) - data["low"]) / (bar_range + 1e-9)
    data["upper_wick_frac"] = (data["high"] - np.maximum(data["open"], data["close"])) / (bar_range + 1e-9)
    data["close_pos"] = (data["close"] - data["low"]) / (bar_range + 1e-9)

    vol_ma = data["volume"].rolling(20, min_periods=20).mean()
    data["vol_ratio"] = data["volume"] / (vol_ma + 1e-9)

    ctx_1h = build_htf_context(df, "1h")
    ctx_4h = build_htf_context(df, "4h")
    data = align_context(data, ctx_1h, "1h")
    data = align_context(data, ctx_4h, "4h")
    return data


def build_event_table(asset: str, data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    idx = data.index
    for i in range(len(data) - 33):
        row = data.iloc[i]
        atr = row["atr_px"]
        if not np.isfinite(atr) or atr <= 0:
            continue
        close = row["close"]

        # Shared context
        cluster_1h4h_poc = abs(row["1h_poc_proxy"] - row["4h_poc_proxy"]) / (atr + 1e-9)
        dist_1h_mid = abs(close - row["1h_range_mid"]) / (atr + 1e-9)
        dist_4h_mid = abs(close - row["4h_range_mid"]) / (atr + 1e-9)

        rows.append({
            "asset": asset,
            "timestamp": idx[i],
            "bar": i,
            "close": close,
            "high": row["high"],
            "low": row["low"],
            "atr_px": atr,
            "body_atr": row["body_atr"],
            "lower_wick_frac": row["lower_wick_frac"],
            "upper_wick_frac": row["upper_wick_frac"],
            "close_pos": row["close_pos"],
            "vol_ratio": row["vol_ratio"],
            "trend_up_4h": float(row["4h_ema20"] > row["4h_ema50"]),
            "trend_down_4h": float(row["4h_ema20"] < row["4h_ema50"]),
            "trend_up_1h": float(row["1h_ema20"] > row["1h_ema50"]),
            "trend_down_1h": float(row["1h_ema20"] < row["1h_ema50"]),
            "ext_below_1h_poc": (row["1h_poc_proxy"] - close) / (atr + 1e-9),
            "ext_above_1h_poc": (close - row["1h_poc_proxy"]) / (atr + 1e-9),
            "ext_below_1h_mid": (row["1h_range_mid"] - close) / (atr + 1e-9),
            "ext_above_1h_mid": (close - row["1h_range_mid"]) / (atr + 1e-9),
            "ext_below_4h_poc": (row["4h_poc_proxy"] - close) / (atr + 1e-9),
            "ext_above_4h_poc": (close - row["4h_poc_proxy"]) / (atr + 1e-9),
            "dist_1h_mid": dist_1h_mid,
            "dist_4h_mid": dist_4h_mid,
            "cluster_1h4h_poc": cluster_1h4h_poc,
            "target_1h_poc": row["1h_poc_proxy"],
            "target_1h_mid": row["1h_range_mid"],
            "target_4h_poc": row["4h_poc_proxy"],
        })
    out = pd.DataFrame(rows)
    out["split"] = add_splits(pd.to_datetime(out["timestamp"]))
    return out


def signal_filter(rows: pd.DataFrame, mode: str, target_type: str, ext_thr: float, wick_thr: float, body_thr: float, trend_filter: str, cluster_filter: str) -> pd.DataFrame:
    out = rows.copy()

    if mode == "vr_long":
        if target_type == "1h_poc":
            out = out[out["ext_below_1h_poc"] >= ext_thr]
        elif target_type == "1h_mid":
            out = out[out["ext_below_1h_mid"] >= ext_thr]
        else:
            out = out[out["ext_below_4h_poc"] >= ext_thr]
        out = out[(out["lower_wick_frac"] >= wick_thr) & (out["body_atr"] >= body_thr)]
        if trend_filter == "with_4h":
            out = out[out["trend_up_4h"] == 1.0]
        elif trend_filter == "against_4h":
            out = out[out["trend_down_4h"] == 1.0]
    else:
        if target_type == "1h_poc":
            out = out[out["ext_above_1h_poc"] >= ext_thr]
        elif target_type == "1h_mid":
            out = out[out["ext_above_1h_mid"] >= ext_thr]
        else:
            out = out[out["ext_above_4h_poc"] >= ext_thr]
        out = out[(out["upper_wick_frac"] >= wick_thr) & ((-out["body_atr"]) >= body_thr)]
        if trend_filter == "with_4h":
            out = out[out["trend_down_4h"] == 1.0]
        elif trend_filter == "against_4h":
            out = out[out["trend_up_4h"] == 1.0]

    if cluster_filter == "tight_poc_cluster":
        out = out[out["cluster_1h4h_poc"] <= 1.5]
    elif cluster_filter == "loose_poc_cluster":
        out = out[out["cluster_1h4h_poc"] <= 2.5]
    return out


def run_asset_strategy(raw_df: pd.DataFrame, events: pd.DataFrame, split_name: str, mode: str, target_type: str, stop_buf: float, hold_bars: int) -> dict:
    rows = events[events["split"] == split_name].sort_values("timestamp")
    if len(rows) == 0:
        start = raw_df.index.min()
        end = raw_df.index.max()
        return compute_metrics([], start, end)

    ts_to_idx = {ts: i for i, ts in enumerate(raw_df.index)}
    opens = raw_df["open"].to_numpy()
    highs = raw_df["high"].to_numpy()
    lows = raw_df["low"].to_numpy()
    trades = []
    busy_until = -1
    direction = 1 if mode == "vr_long" else -1

    for row in rows.itertuples():
        bar = ts_to_idx.get(pd.Timestamp(row.timestamp))
        if bar is None:
            continue
        entry_idx = bar + 1
        last_idx = entry_idx + hold_bars
        if entry_idx <= busy_until or last_idx >= len(raw_df):
            continue

        entry_raw = opens[entry_idx]
        target = getattr(row, f"target_{target_type}")
        if mode == "vr_long":
            if not (np.isfinite(target) and target > entry_raw):
                continue
            stop = row.low - stop_buf * row.atr_px
        else:
            if not (np.isfinite(target) and target < entry_raw):
                continue
            stop = row.high + stop_buf * row.atr_px

        entry = entry_raw * (1.0 + direction * SLIP_RATE)
        exit_price = None
        exit_idx = None
        for j in range(entry_idx + 1, last_idx + 1):
            if mode == "vr_long":
                hit_stop = lows[j] <= stop
                hit_target = highs[j] >= target
                if hit_stop and hit_target:
                    exit_price = stop * (1.0 - SLIP_RATE)
                    exit_idx = j
                    break
                if hit_stop:
                    exit_price = stop * (1.0 - SLIP_RATE)
                    exit_idx = j
                    break
                if hit_target:
                    exit_price = target * (1.0 - SLIP_RATE)
                    exit_idx = j
                    break
            else:
                hit_stop = highs[j] >= stop
                hit_target = lows[j] <= target
                if hit_stop and hit_target:
                    exit_price = stop * (1.0 + SLIP_RATE)
                    exit_idx = j
                    break
                if hit_stop:
                    exit_price = stop * (1.0 + SLIP_RATE)
                    exit_idx = j
                    break
                if hit_target:
                    exit_price = target * (1.0 + SLIP_RATE)
                    exit_idx = j
                    break

        if exit_price is None:
            exit_idx = last_idx
            raw_exit = opens[exit_idx]
            exit_price = raw_exit * (1.0 - direction * SLIP_RATE)

        ret = direction * ((exit_price - entry) / entry) - 2.0 * FEE_RATE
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


def aggregate_split(raw_map: dict, event_map: dict, split_name: str, mode: str, target_type: str, stop_buf: float, hold_bars: int) -> dict:
    asset_metrics = {}
    for asset in ASSETS:
        asset_metrics[asset] = run_asset_strategy(raw_map[asset], event_map[asset], split_name, mode, target_type, stop_buf, hold_bars)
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
    print("Value Reversion Strategy Search")
    print("=" * 70)

    raw_map = {}
    base_events = {}
    for asset, filename in ASSETS.items():
        raw = load_asset(os.path.join(BASE_DIR, filename))
        raw_map[asset] = raw
        frame = build_frame(raw)
        base_events[asset] = build_event_table(asset, frame)
        print(f"[{asset}] event rows={len(base_events[asset]):,}")

    modes = ["vr_long", "vr_short"]
    # Keep the first pass tight and interpretable so we can iterate quickly.
    target_types = ["1h_poc"]
    ext_thrs = [1.5, 2.0]
    wick_thrs = [0.50]
    body_thrs = [0.0]
    trend_filters = ["none", "with_4h"]
    cluster_filters = ["none", "tight_poc_cluster"]
    stop_bufs = [0.0]
    holds = [8, 16, 24]

    rows = []
    for mode in modes:
        for target_type in target_types:
            for ext_thr in ext_thrs:
                for wick_thr in wick_thrs:
                    for body_thr in body_thrs:
                        for trend_filter in trend_filters:
                            for cluster_filter in cluster_filters:
                                filtered_map = {
                                    asset: signal_filter(events, mode, target_type, ext_thr, wick_thr, body_thr, trend_filter, cluster_filter)
                                    for asset, events in base_events.items()
                                }
                                for stop_buf in stop_bufs:
                                    for hold in holds:
                                        val_m = aggregate_split(raw_map, filtered_map, "val", mode, target_type, stop_buf, hold)
                                        test_m = aggregate_split(raw_map, filtered_map, "test", mode, target_type, stop_buf, hold)
                                        blind_m = aggregate_split(raw_map, filtered_map, "blind", mode, target_type, stop_buf, hold)
                                        rows.append({
                                            "mode": mode,
                                            "target_type": target_type,
                                            "ext_thr": ext_thr,
                                            "wick_thr": wick_thr,
                                            "body_thr": body_thr,
                                            "trend_filter": trend_filter,
                                            "cluster_filter": cluster_filter,
                                            "stop_buf": stop_buf,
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
        "# Value Reversion Strategy Search",
        "",
        "Generated: 2026-03-17",
        "",
        "Core logic: price stretches away from higher-timeframe value, 15m rejects the stretch, then reverts back toward value.",
        "",
        "## Top Validation Candidates",
        "",
    ]
    for row in results.head(15).itertuples():
        lines.append(
            f"- {row.mode} | target {row.target_type} | ext {row.ext_thr:.1f} | wick {row.wick_thr:.2f} | "
            f"body {row.body_thr:.2f} | trend {row.trend_filter} | cluster {row.cluster_filter} | "
            f"stop {row.stop_buf:.2f} | hold {int(row.hold_bars)} | "
            f"val {row.val_ann_return:.1%} | test {row.test_ann_return:.1%} | blind {row.blind_ann_return:.1%}"
        )

    lines.extend(["", "## Survivors", ""])
    if len(survivors) == 0:
        lines.append("- No value-reversion rule passed the practical filters.")
    else:
        for row in survivors.head(15).itertuples():
            lines.append(
                f"- {row.mode} | target {row.target_type} | ext {row.ext_thr:.1f} | wick {row.wick_thr:.2f} | "
                f"body {row.body_thr:.2f} | trend {row.trend_filter} | cluster {row.cluster_filter} | "
                f"stop {row.stop_buf:.2f} | hold {int(row.hold_bars)} | "
                f"val {row.val_ann_return:.1%} | test {row.test_ann_return:.1%} | blind {row.blind_ann_return:.1%}"
            )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[REPORT] {REPORT_PATH}")
    print(f"[CSV]    {RESULTS_CSV}")
    print(f"[SURVIVORS] {len(survivors)}")


if __name__ == "__main__":
    main()
