"""
Targeted search: fade high-sample leave-value events back toward value.

Why this exists:
  The high-sample family scan showed that following `leave_up/down` in the
  leave direction is strongly negative after costs. The next interpretable
  question is whether those events are better traded as failed acceptance /
  return-to-value events.
"""

import os

import numpy as np
import pandas as pd

from research import BASE_DIR
from breakout_structure_research import ASSETS, load_asset
from tradable_formula_search import FEE_RATE, SLIP_RATE, TRAIN_END, VAL_END, TEST_END, compute_metrics
from value_area_family_scan import (
    SAMPLE_TARGETS,
    add_splits,
    apply_cooldown,
    build_frame,
    family_mask,
)


REPORT_PATH = os.path.join(BASE_DIR, "value_area_leave_fade_report.md")
SUMMARY_CSV = os.path.join(BASE_DIR, "value_area_leave_fade_candidates.csv")

ZONE_TYPES = ["1h_poc", "1h_mid"]
WIDTHS = [0.75, 1.00]
TREND_FILTERS = ["none", "trade_with_4h", "trade_against_4h"]
EXIT_MODES = ["to_center", "time"]
STOP_BUFS = [0.00, 0.25]
HOLDS = [8, 16]


def zone_center(frame: pd.DataFrame, zone_type: str) -> pd.Series:
    return frame["1h_poc_proxy"] if zone_type == "1h_poc" else frame["1h_range_mid"]


def event_family(mode: str) -> str:
    return "leave_up" if mode == "fade_up" else "leave_down"


def trade_direction(mode: str) -> int:
    return -1 if mode == "fade_up" else 1


def apply_trade_trend_filter(frame: pd.DataFrame, bars: np.ndarray, mode: str, trend_filter: str) -> np.ndarray:
    if trend_filter == "none" or len(bars) == 0:
        return bars

    if mode == "fade_up":
        if trend_filter == "trade_with_4h":
            keep = frame["trend_down_4h"].to_numpy(dtype=float)[bars] == 1.0
        else:
            keep = frame["trend_up_4h"].to_numpy(dtype=float)[bars] == 1.0
    else:
        if trend_filter == "trade_with_4h":
            keep = frame["trend_up_4h"].to_numpy(dtype=float)[bars] == 1.0
        else:
            keep = frame["trend_down_4h"].to_numpy(dtype=float)[bars] == 1.0
    return bars[keep]


def build_event_table(frame: pd.DataFrame, bars: np.ndarray, zone_type: str) -> pd.DataFrame:
    if len(bars) == 0:
        return pd.DataFrame(columns=["bar", "timestamp", "split", "target_center", "event_high", "event_low", "atr_px"])
    out = pd.DataFrame({
        "bar": bars,
        "timestamp": frame.index[bars],
        "target_center": zone_center(frame, zone_type).to_numpy()[bars],
        "event_high": frame["high"].to_numpy()[bars],
        "event_low": frame["low"].to_numpy()[bars],
        "atr_px": frame["atr_px"].to_numpy()[bars],
    })
    out["split"] = add_splits(pd.to_datetime(out["timestamp"]))
    return out


def split_counts(events: pd.DataFrame) -> dict:
    vc = events["split"].value_counts().to_dict()
    return {k: int(vc.get(k, 0)) for k in ["train", "val", "test", "blind"]}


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
    direction = trade_direction(mode)

    for row in rows.itertuples():
        bar = ts_to_idx.get(pd.Timestamp(row.timestamp))
        if bar is None:
            continue
        entry_idx = bar + 1
        last_idx = entry_idx + hold_bars
        if entry_idx <= busy_until or last_idx >= len(raw_df):
            continue

        entry_raw = opens[entry_idx]
        target = row.target_center
        if not np.isfinite(target):
            continue

        if direction == -1:
            if target >= entry_raw:
                continue
            stop = row.event_high + stop_buf * row.atr_px
        else:
            if target <= entry_raw:
                continue
            stop = row.event_low - stop_buf * row.atr_px

        entry = entry_raw * (1.0 + direction * SLIP_RATE)
        exit_price = None
        exit_idx = None

        for j in range(entry_idx + 1, last_idx + 1):
            if direction == 1:
                hit_stop = lows[j] <= stop
                hit_target = exit_mode == "to_center" and highs[j] >= target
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
                hit_target = exit_mode == "to_center" and lows[j] <= target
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


def aggregate_metrics(raw_map: dict, event_map: dict, split_name: str, mode: str, exit_mode: str, stop_buf: float, hold_bars: int) -> dict:
    asset_metrics = {}
    for asset in ASSETS:
        asset_metrics[asset] = run_asset_strategy(raw_map[asset], event_map[asset], split_name, mode, exit_mode, stop_buf, hold_bars)

    out = {}
    for key in ["n_trades", "total_return", "ann_return", "max_dd", "win_rate", "avg_trade", "profit_factor", "trade_sharpe"]:
        vals = [m[key] for m in asset_metrics.values()]
        finite = [v for v in vals if np.isfinite(v)]
        out[key] = float(np.mean(finite)) if finite else float("nan")
    out["min_asset_ann_return"] = float(min(m["ann_return"] for m in asset_metrics.values()))
    out["min_asset_trades"] = int(min(m["n_trades"] for m in asset_metrics.values()))
    out["per_asset"] = asset_metrics
    return out


def sample_pass(row: pd.Series) -> bool:
    return (
        row["min_train_count"] >= SAMPLE_TARGETS["train"]
        and row["min_val_count"] >= SAMPLE_TARGETS["val"]
        and row["min_test_count"] >= SAMPLE_TARGETS["test"]
        and row["min_blind_count"] >= SAMPLE_TARGETS["blind"]
    )


def main() -> None:
    print("=" * 70)
    print("Value-Area Leave Fade Search")
    print("=" * 70)

    raw_map = {}
    frame_map = {}
    for asset, filename in ASSETS.items():
        raw = load_asset(os.path.join(BASE_DIR, filename))
        raw_map[asset] = raw
        frame_map[asset] = build_frame(raw)
        print(f"[{asset}] rows={len(frame_map[asset]):,}")

    rows = []
    modes = ["fade_up", "fade_down"]
    total_jobs = len(modes) * len(ZONE_TYPES) * len(WIDTHS) * len(TREND_FILTERS) * len(EXIT_MODES) * len(STOP_BUFS) * len(HOLDS)
    job_idx = 0

    for mode in modes:
        family = event_family(mode)
        for zone_type in ZONE_TYPES:
            for width in WIDTHS:
                base_bars_map = {}
                for asset, frame in frame_map.items():
                    mask = family_mask(frame, family, zone_type, width)
                    base_bars_map[asset] = apply_cooldown(mask)

                for trend_filter in TREND_FILTERS:
                    event_map = {}
                    counts_by_asset = {}
                    for asset, frame in frame_map.items():
                        bars = apply_trade_trend_filter(frame, base_bars_map[asset], mode, trend_filter)
                        events = build_event_table(frame, bars, zone_type)
                        event_map[asset] = events
                        counts_by_asset[asset] = split_counts(events)

                    min_train_count = min(v["train"] for v in counts_by_asset.values())
                    min_val_count = min(v["val"] for v in counts_by_asset.values())
                    min_test_count = min(v["test"] for v in counts_by_asset.values())
                    min_blind_count = min(v["blind"] for v in counts_by_asset.values())
                    mean_total_count = float(np.mean([len(event_map[a]) for a in ASSETS]))

                    for exit_mode in EXIT_MODES:
                        for stop_buf in STOP_BUFS:
                            for hold in HOLDS:
                                job_idx += 1
                                if job_idx % 20 == 0 or job_idx == total_jobs:
                                    print(f"[GRID] {job_idx}/{total_jobs}")
                                val_m = aggregate_metrics(raw_map, event_map, "val", mode, exit_mode, stop_buf, hold)
                                test_m = aggregate_metrics(raw_map, event_map, "test", mode, exit_mode, stop_buf, hold)
                                blind_m = aggregate_metrics(raw_map, event_map, "blind", mode, exit_mode, stop_buf, hold)
                                rows.append(
                                    {
                                        "mode": mode,
                                        "zone_type": zone_type,
                                        "width": width,
                                        "trend_filter": trend_filter,
                                        "exit_mode": exit_mode,
                                        "stop_buf": stop_buf,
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
        ["sample_pass", "val_ann_return", "test_ann_return", "blind_ann_return"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    summary.to_csv(SUMMARY_CSV, index=False)

    high_sample = summary[summary["sample_pass"]].copy()
    survivors = high_sample[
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
        "# Value-Area Leave Fade Search",
        "",
        "Generated: 2026-03-17",
        "",
        "## Why This Was Tested",
        "",
        "- The high-sample scan showed that following `leave_up/down` in the leave direction was strongly negative.",
        "- This search tests the more interpretable opposite hypothesis: many leave-value events may actually be failed acceptance and should revert back toward value.",
        "",
        "## Setup",
        "",
        "- Event base: `leave_up`, `leave_down` from the high-sample scan",
        "- Trade direction: fade back toward the value center",
        "- Trend filter is defined relative to the fade trade, not the leave direction",
        "- Exit: either fixed time or target back to center",
        "- Costs: fees + slippage included",
        "",
        "## High-Sample Candidates",
        "",
    ]

    seen = set()
    for row in high_sample.itertuples():
        key = (row.mode, row.zone_type, row.width, row.trend_filter)
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            f"- {row.mode} | zone {row.zone_type} | width {row.width:.2f} | trend {row.trend_filter} | "
            f"counts {int(row.min_train_count)}/{int(row.min_val_count)}/{int(row.min_test_count)}/{int(row.min_blind_count)}"
        )
        if len(seen) >= 12:
            break

    lines.extend(["", "## Survivors", ""])
    if len(survivors) == 0:
        lines.append("- No leave-fade rule passed the practical filters yet.")
    else:
        for row in survivors.head(12).itertuples():
            lines.append(
                f"- {row.mode} | zone {row.zone_type} | width {row.width:.2f} | trend {row.trend_filter} | "
                f"exit {row.exit_mode} | stop {row.stop_buf:.2f} | hold {int(row.hold_bars)} | "
                f"val {row.val_ann_return:.1%} | test {row.test_ann_return:.1%} | blind {row.blind_ann_return:.1%}"
            )

    lines.extend(["", "## Best Validation Reads Within High-Sample Set", ""])
    block = high_sample.head(12)
    if len(block) == 0:
        lines.append("- No high-sample fade candidate available.")
    else:
        for row in block.itertuples():
            lines.append(
                f"- {row.mode} | zone {row.zone_type} | width {row.width:.2f} | trend {row.trend_filter} | "
                f"exit {row.exit_mode} | stop {row.stop_buf:.2f} | hold {int(row.hold_bars)} | "
                f"val {row.val_ann_return:.1%} | test {row.test_ann_return:.1%} | blind {row.blind_ann_return:.1%}"
            )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "- If these fade rules work, it means the broad problem with `leave` was not timing but direction: leave-value was better treated as failed acceptance.",
        "- If these fade rules also fail, then the issue is deeper: raw leave-value may be too noisy even as a contrarian event, and the next improvement should focus on regime or acceptance sequence.",
        "",
        f"- `value_area_leave_fade_candidates.csv` stores the full search.",
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[REPORT] {REPORT_PATH}")
    print(f"[CSV]    {SUMMARY_CSV}")
    print(f"[HIGH-SAMPLE] {len(high_sample)}")
    print(f"[SURVIVORS] {len(survivors)}")


if __name__ == "__main__":
    main()
