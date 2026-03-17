"""
Search interpretable trend-pullback-acceptance strategies.

Core idea:
  1. A higher-timeframe trend already exists.
  2. Price pulls back into a higher-timeframe value zone.
  3. 15m prints an acceptance bar back in the trend direction.
  4. Trade the continuation away from value, not the original breakout.

Strategy families:
  - tpa_long: 1h/4h uptrend, pullback to value, bullish 15m re-acceptance
  - tpa_short: 1h/4h downtrend, rally to value, bearish 15m re-acceptance
"""

import os

import numpy as np
import pandas as pd

from research import BASE_DIR, compute_atr, compute_rsi
from breakout_structure_research import ASSETS, load_asset
from htf_context_research import resample_ohlcv, find_pivots, rolling_poc_proxy
from tradable_formula_search import FEE_RATE, SLIP_RATE, TRAIN_END, VAL_END, TEST_END, compute_metrics


REPORT_PATH = os.path.join(BASE_DIR, "trend_pullback_acceptance_report.md")
RESULTS_CSV = os.path.join(BASE_DIR, "trend_pullback_acceptance_candidates.csv")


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

    cols = [
        "ema20",
        "ema50",
        "poc_proxy",
        "range_mid",
        "last_pivot_high",
        "last_pivot_low",
    ]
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
    ema10 = data["close"].ewm(span=10, adjust=False).mean()
    rsi14 = compute_rsi(data["close"], 14)
    vol_ma = data["volume"].rolling(20, min_periods=20).mean()

    data["atr_px"] = atr
    data["ema10"] = ema10
    data["rsi14"] = rsi14
    data["bar_range"] = bar_range
    data["body_atr"] = (data["close"] - data["open"]) / (atr + 1e-9)
    data["close_pos"] = (data["close"] - data["low"]) / (bar_range + 1e-9)
    data["lower_wick_frac"] = (np.minimum(data["open"], data["close"]) - data["low"]) / (bar_range + 1e-9)
    data["upper_wick_frac"] = (data["high"] - np.maximum(data["open"], data["close"])) / (bar_range + 1e-9)
    data["vol_ratio"] = data["volume"] / (vol_ma + 1e-9)

    data["prev_high_1"] = data["high"].shift(1)
    data["prev_low_1"] = data["low"].shift(1)
    data["recent_high_32"] = data["high"].shift(1).rolling(32, min_periods=32).max()
    data["recent_low_32"] = data["low"].shift(1).rolling(32, min_periods=32).min()
    data["recent_high_64"] = data["high"].shift(1).rolling(64, min_periods=64).max()
    data["recent_low_64"] = data["low"].shift(1).rolling(64, min_periods=64).min()
    data["ret_4_atr"] = (data["close"] - data["close"].shift(4)) / (atr + 1e-9)
    data["ret_8_atr"] = (data["close"] - data["close"].shift(8)) / (atr + 1e-9)

    ctx_1h = build_htf_context(df, "1h")
    ctx_4h = build_htf_context(df, "4h")
    data = align_context(data, ctx_1h, "1h")
    data = align_context(data, ctx_4h, "4h")
    return data


def build_event_table(asset: str, data: pd.DataFrame) -> pd.DataFrame:
    base = data.iloc[:-65].copy()
    atr = base["atr_px"] + 1e-9
    close = base["close"]
    out = pd.DataFrame(
        {
            "asset": asset,
            "timestamp": base.index,
            "bar": np.arange(len(base)),
            "close": close,
            "open": base["open"],
            "high": base["high"],
            "low": base["low"],
            "atr_px": base["atr_px"],
            "body_atr": base["body_atr"],
            "close_pos": base["close_pos"],
            "lower_wick_frac": base["lower_wick_frac"],
            "upper_wick_frac": base["upper_wick_frac"],
            "vol_ratio": base["vol_ratio"],
            "rsi14": base["rsi14"],
            "ret_4_atr": base["ret_4_atr"],
            "ret_8_atr": base["ret_8_atr"],
            "trend_up_1h": (base["1h_ema20"] > base["1h_ema50"]).astype(float),
            "trend_down_1h": (base["1h_ema20"] < base["1h_ema50"]).astype(float),
            "trend_up_4h": (base["4h_ema20"] > base["4h_ema50"]).astype(float),
            "trend_down_4h": (base["4h_ema20"] < base["4h_ema50"]).astype(float),
            "pullback_from_high_32": (base["recent_high_32"] - close) / atr,
            "pullback_from_high_64": (base["recent_high_64"] - close) / atr,
            "rally_from_low_32": (close - base["recent_low_32"]) / atr,
            "rally_from_low_64": (close - base["recent_low_64"]) / atr,
            "dist_1h_poc": (close - base["1h_poc_proxy"]).abs() / atr,
            "dist_1h_mid": (close - base["1h_range_mid"]).abs() / atr,
            "dist_4h_poc": (close - base["4h_poc_proxy"]).abs() / atr,
            "dist_4h_pivot_low": (close - base["4h_last_pivot_low"]).abs() / atr,
            "dist_4h_pivot_high": (close - base["4h_last_pivot_high"]).abs() / atr,
            "close_above_prev_high": (close > base["prev_high_1"]).astype(float),
            "close_below_prev_low": (close < base["prev_low_1"]).astype(float),
            "close_above_ema10": (close > base["ema10"]).astype(float),
            "close_below_ema10": (close < base["ema10"]).astype(float),
            "target_recent_high_32": base["recent_high_32"],
            "target_recent_low_32": base["recent_low_32"],
        }
    )
    out = out[np.isfinite(out["atr_px"]) & (out["atr_px"] > 0)].copy().reset_index(drop=True)
    out["split"] = add_splits(pd.to_datetime(out["timestamp"]))
    return out


def zone_distance_col(mode: str, zone_type: str) -> str:
    if zone_type == "1h_poc":
        return "dist_1h_poc"
    if zone_type == "1h_mid":
        return "dist_1h_mid"
    if zone_type == "4h_poc":
        return "dist_4h_poc"
    if mode == "tpa_long":
        return "dist_4h_pivot_low"
    return "dist_4h_pivot_high"


def signal_filter(
    rows: pd.DataFrame,
    mode: str,
    zone_type: str,
    trend_mode: str,
    pullback_thr: float,
    zone_thr: float,
    body_thr: float,
    close_pos_thr: float,
    trigger: str,
    wick_thr: float,
    vol_thr: float,
) -> pd.DataFrame:
    out = rows.copy()
    dist_col = zone_distance_col(mode, zone_type)
    out = out[out[dist_col] <= zone_thr]
    out = out[out["vol_ratio"] >= vol_thr]

    if mode == "tpa_long":
        if trend_mode == "4h_only":
            out = out[out["trend_up_4h"] == 1.0]
        else:
            out = out[(out["trend_up_1h"] == 1.0) & (out["trend_up_4h"] == 1.0)]
        out = out[out["pullback_from_high_32"] >= pullback_thr]
        out = out[out["ret_4_atr"] <= -0.25]
        out = out[(out["body_atr"] >= body_thr) & (out["close_pos"] >= close_pos_thr)]
        out = out[out["lower_wick_frac"] >= wick_thr]
        if trigger == "prev_high":
            out = out[out["close_above_prev_high"] == 1.0]
        else:
            out = out[out["close_above_ema10"] == 1.0]
    else:
        if trend_mode == "4h_only":
            out = out[out["trend_down_4h"] == 1.0]
        else:
            out = out[(out["trend_down_1h"] == 1.0) & (out["trend_down_4h"] == 1.0)]
        out = out[out["rally_from_low_32"] >= pullback_thr]
        out = out[out["ret_4_atr"] >= 0.25]
        out = out[((-out["body_atr"]) >= body_thr) & ((1.0 - out["close_pos"]) >= close_pos_thr)]
        out = out[out["upper_wick_frac"] >= wick_thr]
        if trigger == "prev_high":
            out = out[out["close_below_prev_low"] == 1.0]
        else:
            out = out[out["close_below_ema10"] == 1.0]

    return out


def run_asset_strategy(
    raw_df: pd.DataFrame,
    events: pd.DataFrame,
    split_name: str,
    mode: str,
    exit_mode: str,
    stop_buf: float,
    hold_bars: int,
) -> dict:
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
    direction = 1 if mode == "tpa_long" else -1

    for row in rows.itertuples():
        bar = ts_to_idx.get(pd.Timestamp(row.timestamp))
        if bar is None:
            continue
        entry_idx = bar + 1
        last_idx = entry_idx + hold_bars
        if entry_idx <= busy_until or last_idx >= len(raw_df):
            continue

        entry_raw = opens[entry_idx]
        if direction == 1:
            stop = row.low - stop_buf * row.atr_px
            target = row.target_recent_high_32
            if exit_mode == "to_swing" and (not np.isfinite(target) or target <= entry_raw):
                continue
        else:
            stop = row.high + stop_buf * row.atr_px
            target = row.target_recent_low_32
            if exit_mode == "to_swing" and (not np.isfinite(target) or target >= entry_raw):
                continue

        entry = entry_raw * (1.0 + direction * SLIP_RATE)
        exit_price = None
        exit_idx = None

        for j in range(entry_idx + 1, last_idx + 1):
            if direction == 1:
                hit_stop = lows[j] <= stop
                hit_target = exit_mode == "to_swing" and highs[j] >= target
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
                hit_target = exit_mode == "to_swing" and lows[j] <= target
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


def aggregate_split(
    raw_map: dict,
    event_map: dict,
    split_name: str,
    mode: str,
    exit_mode: str,
    stop_buf: float,
    hold_bars: int,
) -> dict:
    asset_metrics = {}
    for asset in ASSETS:
        asset_metrics[asset] = run_asset_strategy(raw_map[asset], event_map[asset], split_name, mode, exit_mode, stop_buf, hold_bars)

    mean_metrics = {}
    for key in ["n_trades", "total_return", "ann_return", "max_dd", "win_rate", "avg_trade", "profit_factor", "trade_sharpe"]:
        vals = [m[key] for m in asset_metrics.values()]
        finite = [v for v in vals if np.isfinite(v)]
        mean_metrics[key] = float(np.mean(finite)) if finite else float("nan")
    mean_metrics["min_asset_ann_return"] = float(min(m["ann_return"] for m in asset_metrics.values()))
    mean_metrics["min_asset_trades"] = int(min(m["n_trades"] for m in asset_metrics.values()))
    mean_metrics["worst_asset_dd"] = float(min(m["max_dd"] for m in asset_metrics.values()))
    mean_metrics["per_asset"] = asset_metrics
    return mean_metrics


def candidate_score(m: dict) -> float:
    return (
        m["ann_return"] * 1.5
        + m["trade_sharpe"] * 0.25
        + m["avg_trade"] * 40.0
        + m["win_rate"] * 0.20
        + m["min_asset_ann_return"] * 0.75
        + m["worst_asset_dd"] * 0.5
    )


def main() -> None:
    print("=" * 70)
    print("Trend Pullback Acceptance Search")
    print("=" * 70)

    raw_map = {}
    base_events = {}
    for asset, filename in ASSETS.items():
        raw = load_asset(os.path.join(BASE_DIR, filename))
        raw_map[asset] = raw
        frame = build_frame(raw)
        base_events[asset] = build_event_table(asset, frame)
        print(f"[{asset}] event rows={len(base_events[asset]):,}")

    modes = ["tpa_long", "tpa_short"]
    zone_types = ["1h_poc", "1h_mid", "4h_pivot"]
    trend_modes = ["both"]
    pullback_thrs = [1.5]
    zone_thrs = [1.00]
    body_thrs = [0.20]
    close_pos_thrs = [0.60, 0.75]
    triggers = ["ema10", "prev_high"]
    wick_thrs = [0.10]
    vol_thrs = [1.00]
    exit_modes = ["time", "to_swing"]
    stop_bufs = [0.00]
    holds = [8, 16]

    rows = []
    total_jobs = (
        len(modes)
        * len(zone_types)
        * len(trend_modes)
        * len(pullback_thrs)
        * len(zone_thrs)
        * len(body_thrs)
        * len(close_pos_thrs)
        * len(triggers)
        * len(wick_thrs)
        * len(vol_thrs)
        * len(exit_modes)
        * len(stop_bufs)
        * len(holds)
    )
    job_idx = 0
    for mode in modes:
        for zone_type in zone_types:
            for trend_mode in trend_modes:
                for pullback_thr in pullback_thrs:
                    for zone_thr in zone_thrs:
                        for body_thr in body_thrs:
                            for close_pos_thr in close_pos_thrs:
                                for trigger in triggers:
                                    for wick_thr in wick_thrs:
                                        for vol_thr in vol_thrs:
                                            filtered_map = {
                                                asset: signal_filter(
                                                    events,
                                                    mode,
                                                    zone_type,
                                                    trend_mode,
                                                    pullback_thr,
                                                    zone_thr,
                                                    body_thr,
                                                    close_pos_thr,
                                                    trigger,
                                                    wick_thr,
                                                    vol_thr,
                                                )
                                                for asset, events in base_events.items()
                                            }
                                            for exit_mode in exit_modes:
                                                for stop_buf in stop_bufs:
                                                    for hold in holds:
                                                        job_idx += 1
                                                        if job_idx % 100 == 0 or job_idx == total_jobs:
                                                            print(f"[GRID] {job_idx}/{total_jobs}")
                                                        val_m = aggregate_split(raw_map, filtered_map, "val", mode, exit_mode, stop_buf, hold)
                                                        test_m = aggregate_split(raw_map, filtered_map, "test", mode, exit_mode, stop_buf, hold)
                                                        blind_m = aggregate_split(raw_map, filtered_map, "blind", mode, exit_mode, stop_buf, hold)
                                                        rows.append(
                                                            {
                                                                "mode": mode,
                                                                "zone_type": zone_type,
                                                                "trend_mode": trend_mode,
                                                                "pullback_thr": pullback_thr,
                                                                "zone_thr": zone_thr,
                                                                "body_thr": body_thr,
                                                                "close_pos_thr": close_pos_thr,
                                                                "trigger": trigger,
                                                                "wick_thr": wick_thr,
                                                                "vol_thr": vol_thr,
                                                                "exit_mode": exit_mode,
                                                                "stop_buf": stop_buf,
                                                                "hold_bars": hold,
                                                                "val_score": candidate_score(val_m),
                                                                "val_ann_return": val_m["ann_return"],
                                                                "val_avg_trade": val_m["avg_trade"],
                                                                "val_win_rate": val_m["win_rate"],
                                                                "val_trade_sharpe": val_m["trade_sharpe"],
                                                                "val_min_asset_ann": val_m["min_asset_ann_return"],
                                                                "val_min_asset_trades": val_m["min_asset_trades"],
                                                                "test_ann_return": test_m["ann_return"],
                                                                "test_avg_trade": test_m["avg_trade"],
                                                                "test_win_rate": test_m["win_rate"],
                                                                "test_trade_sharpe": test_m["trade_sharpe"],
                                                                "test_min_asset_ann": test_m["min_asset_ann_return"],
                                                                "blind_ann_return": blind_m["ann_return"],
                                                                "blind_avg_trade": blind_m["avg_trade"],
                                                                "blind_win_rate": blind_m["win_rate"],
                                                                "blind_trade_sharpe": blind_m["trade_sharpe"],
                                                                "blind_min_asset_ann": blind_m["min_asset_ann_return"],
                                                            }
                                                        )

    results = pd.DataFrame(rows).sort_values("val_score", ascending=False).reset_index(drop=True)
    results.to_csv(RESULTS_CSV, index=False)

    survivors = results[
        (results["val_ann_return"] > 0.00)
        & (results["test_ann_return"] > 0.00)
        & (results["blind_ann_return"] > 0.00)
        & (results["val_avg_trade"] > 0.0002)
        & (results["test_avg_trade"] > 0.0001)
        & (results["blind_avg_trade"] > 0.0001)
        & (results["val_min_asset_ann"] > -0.10)
        & (results["test_min_asset_ann"] > -0.15)
        & (results["blind_min_asset_ann"] > -0.15)
    ].copy()

    lines = [
        "# Trend Pullback Acceptance Search",
        "",
        "Generated: 2026-03-17",
        "",
        "Core logic: higher-timeframe trend already exists, price pulls back into value, then 15m re-accepts the trend direction.",
        "",
        "## Top Validation Candidates",
        "",
    ]
    for row in results.head(15).itertuples():
        lines.append(
            f"- {row.mode} | zone {row.zone_type} | trend {row.trend_mode} | pullback {row.pullback_thr:.1f} | "
            f"zone_thr {row.zone_thr:.2f} | body {row.body_thr:.2f} | close_pos {row.close_pos_thr:.2f} | "
            f"trigger {row.trigger} | wick {row.wick_thr:.2f} | vol {row.vol_thr:.2f} | "
            f"exit {row.exit_mode} | stop {row.stop_buf:.2f} | hold {int(row.hold_bars)} | "
            f"val {row.val_ann_return:.1%} | test {row.test_ann_return:.1%} | blind {row.blind_ann_return:.1%}"
        )

    lines.extend(["", "## Survivors", ""])
    if len(survivors) == 0:
        lines.append("- No trend-pullback-acceptance rule passed the practical filters.")
    else:
        for row in survivors.head(15).itertuples():
            lines.append(
                f"- {row.mode} | zone {row.zone_type} | trend {row.trend_mode} | pullback {row.pullback_thr:.1f} | "
                f"zone_thr {row.zone_thr:.2f} | body {row.body_thr:.2f} | close_pos {row.close_pos_thr:.2f} | "
                f"trigger {row.trigger} | wick {row.wick_thr:.2f} | vol {row.vol_thr:.2f} | "
                f"exit {row.exit_mode} | stop {row.stop_buf:.2f} | hold {int(row.hold_bars)} | "
                f"val {row.val_ann_return:.1%} | test {row.test_ann_return:.1%} | blind {row.blind_ann_return:.1%}"
            )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[REPORT] {REPORT_PATH}")
    print(f"[CSV]    {RESULTS_CSV}")
    print(f"[SURVIVORS] {len(survivors)}")


if __name__ == "__main__":
    main()
