"""
Scan high-sample value-area event families before deeper strategy design.

Goal:
  1. Find broad, repeatable value-area event families with enough samples.
  2. Measure baseline cost-adjusted behavior first.
  3. Compare a simple sequence improvement against the raw event.

Families:
  - reenter_up / reenter_down:
      price comes from outside the value band and regains value
  - leave_up / leave_down:
      price leaves the value band in one direction
  - hold2_up / hold2_down:
      a simple two-bar re-acceptance sequence after regaining value
"""

import os

import numpy as np
import pandas as pd

from research import BASE_DIR, compute_atr
from breakout_structure_research import ASSETS, load_asset
from htf_context_research import resample_ohlcv, rolling_poc_proxy
from tradable_formula_search import FEE_RATE, SLIP_RATE, TRAIN_END, VAL_END, TEST_END, compute_metrics


REPORT_PATH = os.path.join(BASE_DIR, "value_area_family_scan_report.md")
SUMMARY_CSV = os.path.join(BASE_DIR, "value_area_family_scan_summary.csv")

ZONE_TYPES = ["1h_poc", "1h_mid"]
WIDTHS = [0.75, 1.00]
FAMILIES = ["reenter_up", "reenter_down", "leave_up", "leave_down", "hold2_up", "hold2_down"]
TREND_FILTERS = ["none", "with_4h"]
HOLDS = [8, 16]
COOLDOWN_BARS = 4

SAMPLE_TARGETS = {
    "train": 300,
    "val": 120,
    "test": 120,
    "blind": 60,
}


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
    return htf[["ema20", "ema50", "poc_proxy", "range_mid"]].copy()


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
    frame = df.copy()
    frame["atr_px"] = compute_atr(frame, 14)
    ctx_1h = build_htf_context(df, "1h")
    ctx_4h = build_htf_context(df, "4h")
    frame = align_context(frame, ctx_1h, "1h")
    frame = align_context(frame, ctx_4h, "4h")
    frame["trend_up_4h"] = (frame["4h_ema20"] > frame["4h_ema50"]).astype(float)
    frame["trend_down_4h"] = (frame["4h_ema20"] < frame["4h_ema50"]).astype(float)
    return frame


def zone_bounds(frame: pd.DataFrame, zone_type: str, width: float) -> tuple[pd.Series, pd.Series, pd.Series]:
    center = frame["1h_poc_proxy"] if zone_type == "1h_poc" else frame["1h_range_mid"]
    band = width * frame["atr_px"]
    return center, center - band, center + band


def family_mask(frame: pd.DataFrame, family: str, zone_type: str, width: float) -> pd.Series:
    close = frame["close"]
    center, lower, upper = zone_bounds(frame, zone_type, width)
    close_prev = close.shift(1)
    close_prev2 = close.shift(2)
    center_prev = center.shift(1)
    center_prev2 = center.shift(2)
    lower_prev = lower.shift(1)
    lower_prev2 = lower.shift(2)
    upper_prev = upper.shift(1)
    upper_prev2 = upper.shift(2)

    prev_inside = (close_prev >= lower_prev) & (close_prev <= upper_prev)
    valid = center.notna() & lower.notna() & upper.notna() & frame["atr_px"].notna() & (frame["atr_px"] > 0)

    if family == "reenter_up":
        mask = (close_prev < lower_prev) & (close >= center)
    elif family == "reenter_down":
        mask = (close_prev > upper_prev) & (close <= center)
    elif family == "leave_up":
        mask = prev_inside & (close > upper)
    elif family == "leave_down":
        mask = prev_inside & (close < lower)
    elif family == "hold2_up":
        mask = (close_prev2 < lower_prev2) & (close_prev >= center_prev) & (close >= center)
    elif family == "hold2_down":
        mask = (close_prev2 > upper_prev2) & (close_prev <= center_prev) & (close <= center)
    else:
        raise ValueError(family)

    return (valid & mask).fillna(False)


def apply_trend_filter(frame: pd.DataFrame, mask: pd.Series, family: str, trend_filter: str) -> pd.Series:
    if trend_filter == "none":
        return mask
    if family.endswith("_up"):
        return mask & (frame["trend_up_4h"] == 1.0)
    return mask & (frame["trend_down_4h"] == 1.0)


def apply_cooldown(mask: pd.Series, cooldown_bars: int = COOLDOWN_BARS) -> np.ndarray:
    idx = np.flatnonzero(mask.to_numpy(dtype=bool))
    if len(idx) == 0:
        return idx
    kept = []
    last = -10**9
    for i in idx:
        if i - last < cooldown_bars:
            continue
        kept.append(i)
        last = i
    return np.array(kept, dtype=int)


def build_event_table(frame: pd.DataFrame, bars: np.ndarray) -> pd.DataFrame:
    if len(bars) == 0:
        return pd.DataFrame(columns=["bar", "timestamp", "split"])
    out = pd.DataFrame({
        "bar": bars,
        "timestamp": frame.index[bars],
    })
    out["split"] = add_splits(pd.to_datetime(out["timestamp"]))
    return out


def split_counts(events: pd.DataFrame) -> dict:
    vc = events["split"].value_counts().to_dict()
    return {k: int(vc.get(k, 0)) for k in ["train", "val", "test", "blind"]}


def run_asset_strategy(raw_df: pd.DataFrame, events: pd.DataFrame, split_name: str, direction: int, hold_bars: int) -> dict:
    rows = events[events["split"] == split_name].sort_values("timestamp")
    if len(rows) == 0:
        start = raw_df.index.min()
        end = raw_df.index.max()
        return compute_metrics([], start, end)

    ts_to_idx = {ts: i for i, ts in enumerate(raw_df.index)}
    opens = raw_df["open"].to_numpy()
    trades = []
    busy_until = -1

    for row in rows.itertuples():
        bar = ts_to_idx.get(pd.Timestamp(row.timestamp))
        if bar is None:
            continue
        entry_idx = bar + 1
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


def aggregate_metrics(raw_map: dict, event_map: dict, split_name: str, direction: int, hold_bars: int) -> dict:
    asset_metrics = {}
    for asset in ASSETS:
        asset_metrics[asset] = run_asset_strategy(raw_map[asset], event_map[asset], split_name, direction, hold_bars)

    out = {}
    for key in ["n_trades", "total_return", "ann_return", "max_dd", "win_rate", "avg_trade", "profit_factor", "trade_sharpe"]:
        vals = [m[key] for m in asset_metrics.values()]
        finite = [v for v in vals if np.isfinite(v)]
        out[key] = float(np.mean(finite)) if finite else float("nan")
    out["min_asset_ann_return"] = float(min(m["ann_return"] for m in asset_metrics.values()))
    out["min_asset_trades"] = int(min(m["n_trades"] for m in asset_metrics.values()))
    out["per_asset"] = asset_metrics
    return out


def family_direction(family: str) -> int:
    return 1 if family.endswith("_up") else -1


def sample_pass(row: pd.Series) -> bool:
    return (
        row["min_train_count"] >= SAMPLE_TARGETS["train"]
        and row["min_val_count"] >= SAMPLE_TARGETS["val"]
        and row["min_test_count"] >= SAMPLE_TARGETS["test"]
        and row["min_blind_count"] >= SAMPLE_TARGETS["blind"]
    )


def main() -> None:
    print("=" * 70)
    print("Value-Area Family Scan")
    print("=" * 70)

    raw_map = {}
    frame_map = {}
    for asset, filename in ASSETS.items():
        raw = load_asset(os.path.join(BASE_DIR, filename))
        raw_map[asset] = raw
        frame_map[asset] = build_frame(raw)
        print(f"[{asset}] rows={len(frame_map[asset]):,}")

    rows = []
    total_jobs = len(ZONE_TYPES) * len(WIDTHS) * len(FAMILIES) * len(TREND_FILTERS) * len(HOLDS)
    job_idx = 0

    for zone_type in ZONE_TYPES:
        for width in WIDTHS:
            for family in FAMILIES:
                for trend_filter in TREND_FILTERS:
                    event_map = {}
                    counts_by_asset = {}
                    for asset, frame in frame_map.items():
                        mask = family_mask(frame, family, zone_type, width)
                        mask = apply_trend_filter(frame, mask, family, trend_filter)
                        bars = apply_cooldown(mask)
                        events = build_event_table(frame, bars)
                        event_map[asset] = events
                        counts_by_asset[asset] = split_counts(events)

                    min_train_count = min(v["train"] for v in counts_by_asset.values())
                    min_val_count = min(v["val"] for v in counts_by_asset.values())
                    min_test_count = min(v["test"] for v in counts_by_asset.values())
                    min_blind_count = min(v["blind"] for v in counts_by_asset.values())
                    mean_total_count = float(np.mean([len(event_map[a]) for a in ASSETS]))

                    for hold in HOLDS:
                        job_idx += 1
                        if job_idx % 20 == 0 or job_idx == total_jobs:
                            print(f"[GRID] {job_idx}/{total_jobs}")
                        direction = family_direction(family)
                        val_m = aggregate_metrics(raw_map, event_map, "val", direction, hold)
                        test_m = aggregate_metrics(raw_map, event_map, "test", direction, hold)
                        blind_m = aggregate_metrics(raw_map, event_map, "blind", direction, hold)
                        rows.append(
                            {
                                "zone_type": zone_type,
                                "width": width,
                                "family": family,
                                "trend_filter": trend_filter,
                                "hold_bars": hold,
                                "mean_total_count": mean_total_count,
                                "min_train_count": min_train_count,
                                "min_val_count": min_val_count,
                                "min_test_count": min_test_count,
                                "min_blind_count": min_blind_count,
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

    summary = pd.DataFrame(rows)
    summary["sample_pass"] = summary.apply(sample_pass, axis=1)
    summary = summary.sort_values(
        ["sample_pass", "mean_total_count", "val_ann_return"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    summary.to_csv(SUMMARY_CSV, index=False)

    high_sample = summary[summary["sample_pass"]].copy()
    strongest = high_sample[
        (high_sample["val_ann_return"] > 0.0)
        & (high_sample["test_ann_return"] > 0.0)
        & (high_sample["blind_ann_return"] > 0.0)
        & (high_sample["val_avg_trade"] > 0.0001)
        & (high_sample["test_avg_trade"] > 0.00005)
        & (high_sample["blind_avg_trade"] > 0.00005)
        & (high_sample["val_min_asset_ann"] > -0.15)
        & (high_sample["test_min_asset_ann"] > -0.20)
        & (high_sample["blind_min_asset_ann"] > -0.20)
    ].copy()

    lines = [
        "# Value-Area High-Sample Family Scan",
        "",
        "Generated: 2026-03-17",
        "",
        "## Goal",
        "",
        "- Start from broad, high-sample value-area event families instead of narrow pattern stacking.",
        "- Measure baseline tradability first.",
        "- Compare simple sequence logic against raw re-entry / leave-value events.",
        "",
        "## Setup",
        "",
        "- Value references: `1h_poc`, `1h_mid`",
        "- Value band widths: `0.75 ATR`, `1.00 ATR`",
        "- Families: `reenter`, `leave`, `hold2`",
        "- Trend filter: none vs aligned 4h trend",
        "- Exit: next-bar open entry, fixed 8 or 16 bar hold, fees and slippage included",
        f"- Sample targets per asset: train>={SAMPLE_TARGETS['train']}, val>={SAMPLE_TARGETS['val']}, test>={SAMPLE_TARGETS['test']}, blind>={SAMPLE_TARGETS['blind']}",
        "",
        "## High-Sample Families",
        "",
    ]

    if len(high_sample) == 0:
        lines.append("- No family met the sample targets across all assets and splits.")
    else:
        seen = set()
        for row in high_sample.itertuples():
            key = (row.zone_type, row.width, row.family, row.trend_filter)
            if key in seen:
                continue
            seen.add(key)
            lines.append(
                f"- {row.family} | zone {row.zone_type} | width {row.width:.2f} | trend {row.trend_filter} | "
                f"min counts train/val/test/blind = {int(row.min_train_count)}/{int(row.min_val_count)}/{int(row.min_test_count)}/{int(row.min_blind_count)}"
            )
            if len(seen) >= 12:
                break

    lines.extend(["", "## Strongest Sample-Rich Candidates", ""])
    if len(strongest) == 0:
        lines.append("- No high-sample family passed the practical out-of-sample filters yet.")
    else:
        for row in strongest.head(12).itertuples():
            lines.append(
                f"- {row.family} | zone {row.zone_type} | width {row.width:.2f} | trend {row.trend_filter} | hold {int(row.hold_bars)} | "
                f"val {row.val_ann_return:.1%} | test {row.test_ann_return:.1%} | blind {row.blind_ann_return:.1%}"
            )

    lines.extend(["", "## Best Validation Reads Within High-Sample Families", ""])
    block = high_sample.sort_values(["val_ann_return", "mean_total_count"], ascending=[False, False]).head(12)
    if len(block) == 0:
        lines.append("- No high-sample family available for ranking.")
    else:
        for row in block.itertuples():
            lines.append(
                f"- {row.family} | zone {row.zone_type} | width {row.width:.2f} | trend {row.trend_filter} | hold {int(row.hold_bars)} | "
                f"counts {int(row.min_train_count)}/{int(row.min_val_count)}/{int(row.min_test_count)}/{int(row.min_blind_count)} | "
                f"val {row.val_ann_return:.1%} | test {row.test_ann_return:.1%} | blind {row.blind_ann_return:.1%}"
            )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "- `reenter` tests raw regain of value from outside the band.",
        "- `leave` tests whether leaving value itself is directional enough.",
        "- `hold2` tests a minimal acceptance sequence without collapsing into a low-sample pattern.",
        "- If `hold2` beats raw `reenter` while keeping sample size healthy, that supports the idea that acceptance is a sequence rather than a single bar.",
        "- If all high-sample families stay weak, the next improvement should focus on better value definition or better regime segmentation, not more indicator stacking.",
        "",
        "- `value_area_family_scan_summary.csv` stores the full scan.",
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[REPORT] {REPORT_PATH}")
    print(f"[CSV]    {SUMMARY_CSV}")
    print(f"[HIGH-SAMPLE] {len(high_sample)}")
    print(f"[STRONG] {len(strongest)}")


if __name__ == "__main__":
    main()
