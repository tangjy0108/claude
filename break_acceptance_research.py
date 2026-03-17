"""
Study event-bar acceptance / rejection features for range breaks.

Idea:
  If broad pre-event context cannot cleanly separate successful vs failed breaks,
  the event bar itself may contain the decisive information.
"""

import os

import numpy as np
import pandas as pd

from research import BASE_DIR, compute_atr
from breakout_structure_research import ASSETS, load_asset
from break_definition_research import range_break_events
from failed_break_research import ATR_MOVE_THRESHOLD, OUTCOME_HORIZON, outcome_label


REPORT_PATH = os.path.join(BASE_DIR, "break_acceptance_report.md")
SUMMARY_CSV = os.path.join(BASE_DIR, "break_acceptance_summary.csv")
MIN_GROUP = 50

FEATURES = [
    "break_strength_atr",
    "bar_return_atr",
    "body_frac",
    "close_extreme_frac",
    "rejection_wick_frac",
    "range_expansion",
    "vol_ratio",
]


def build_event_frame(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    atr = compute_atr(data, 14)
    prev_high = data["high"].shift(1).rolling(20, min_periods=20).max()
    prev_low = data["low"].shift(1).rolling(20, min_periods=20).min()
    bar_range = (data["high"] - data["low"]).replace(0, np.nan)
    volume_ma = data["volume"].rolling(20, min_periods=20).mean()

    for h in (OUTCOME_HORIZON,):
        data[f"fwd_ret_{h}"] = data["close"].shift(-h) / data["close"] - 1.0

    data["atr_pct"] = atr / (data["close"] + 1e-9)
    data["prev_high"] = prev_high
    data["prev_low"] = prev_low
    data["bar_range"] = bar_range
    data["bar_return_atr_raw"] = (data["close"] - data["open"]) / (atr + 1e-9)
    data["body_frac"] = (data["close"] - data["open"]).abs() / (bar_range + 1e-9)
    data["vol_ratio"] = data["volume"] / (volume_ma + 1e-9)
    data["range_expansion"] = bar_range / (atr + 1e-9)
    return data


def enrich_directional_features(frame: pd.DataFrame, direction: str) -> pd.DataFrame:
    out = frame.copy()
    if direction == "up":
        out["break_strength_atr"] = (out["close"] - out["prev_high"]) / (out["atr_pct"] * out["close"] + 1e-9)
        out["bar_return_atr"] = out["bar_return_atr_raw"]
        out["close_extreme_frac"] = (out["close"] - out["low"]) / (out["bar_range"] + 1e-9)
        out["rejection_wick_frac"] = (out["high"] - out["close"]) / (out["bar_range"] + 1e-9)
    else:
        out["break_strength_atr"] = (out["prev_low"] - out["close"]) / (out["atr_pct"] * out["close"] + 1e-9)
        out["bar_return_atr"] = -out["bar_return_atr_raw"]
        out["close_extreme_frac"] = (out["high"] - out["close"]) / (out["bar_range"] + 1e-9)
        out["rejection_wick_frac"] = (out["close"] - out["low"]) / (out["bar_range"] + 1e-9)
    return out


def percentile(series: pd.Series, subset: pd.Series) -> float:
    s = series.replace([np.inf, -np.inf], np.nan).dropna()
    sub = subset.replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) == 0 or len(sub) == 0:
        return np.nan
    return float((sub.apply(lambda x: (s <= x).mean())).mean() * 100.0)


def summarize_direction(asset: str, direction: str, data: pd.DataFrame, events: pd.DataFrame) -> list[dict]:
    sub = events[events["direction"] == direction].copy()
    if len(sub) == 0:
        return []

    frame = data.iloc[sub["bar"].to_numpy()].copy()
    frame = enrich_directional_features(frame, direction)
    frame["outcome"] = outcome_label(frame, direction)
    frame = frame[frame["outcome"].isin(["success", "failure"])].copy()
    counts = frame["outcome"].value_counts().to_dict()
    if counts.get("success", 0) < MIN_GROUP or counts.get("failure", 0) < MIN_GROUP:
        return []

    rows = []
    for feature in FEATURES:
        success = frame.loc[frame["outcome"] == "success", feature]
        failure = frame.loc[frame["outcome"] == "failure", feature]
        rows.append({
            "asset": asset,
            "direction": direction,
            "feature": feature,
            "success_pct": percentile(frame[feature], success),
            "failure_pct": percentile(frame[feature], failure),
            "gap_pct": percentile(frame[feature], success) - percentile(frame[feature], failure),
            "success_mean": float(success.mean()),
            "failure_mean": float(failure.mean()),
            "n_success": int(counts.get("success", 0)),
            "n_failure": int(counts.get("failure", 0)),
        })
    return rows


def common_discriminators(summary: pd.DataFrame, direction: str) -> list[tuple[str, float]]:
    sub = summary[summary["direction"] == direction]
    common = []
    for feature in FEATURES:
        f = sub[sub["feature"] == feature]
        if len(f) != len(ASSETS):
            continue
        if all(f["success_pct"] >= 55) and all(f["failure_pct"] <= 45):
            common.append((feature, float(f["gap_pct"].mean())))
        elif all(f["success_pct"] <= 45) and all(f["failure_pct"] >= 55):
            common.append((feature, float(f["gap_pct"].mean())))
    common.sort(key=lambda x: abs(x[1]), reverse=True)
    return common


def write_report(summary: pd.DataFrame) -> None:
    summary.to_csv(SUMMARY_CSV, index=False)
    lines = [
        "# Break Acceptance / Rejection Research",
        "",
        "Generated: 2026-03-13",
        "",
        "## Setup",
        "",
        "- Event family: `range_break`",
        f"- Outcome horizon: {OUTCOME_HORIZON} bars",
        f"- Success/failure threshold: {ATR_MOVE_THRESHOLD:.2f} x ATR%",
        "- Focus: event-bar quality rather than earlier context",
        "",
    ]

    for direction in ("up", "down"):
        block = summary[summary["direction"] == direction]
        lines.extend([f"## {direction}", ""])
        count_rows = block[["asset", "n_success", "n_failure"]].drop_duplicates()
        for _, row in count_rows.iterrows():
            lines.append(f"- {row['asset']}: success {int(row['n_success'])}, failure {int(row['n_failure'])}")

        lines.extend(["", "### Common Cross-Asset Discriminators", ""])
        common = common_discriminators(summary, direction)
        if common:
            for feature, gap in common:
                tilt = "higher" if gap > 0 else "lower"
                lines.append(f"- `{feature}` is consistently {tilt} for successful {direction} breaks than failed ones (avg gap {gap:.1f} pct points).")
        else:
            lines.append(f"- No event-bar feature cleanly separated successful and failed {direction} breaks across all three assets.")

        lines.extend(["", "### Per-Asset Strongest Gaps", ""])
        for asset in ASSETS:
            asset_block = block[block["asset"] == asset].copy()
            top = asset_block.reindex(asset_block["gap_pct"].abs().sort_values(ascending=False).index).head(5)
            desc = ", ".join(
                f"{r.feature} (succ {r.success_pct:.1f}pct vs fail {r.failure_pct:.1f}pct)"
                for r in top.itertuples()
            )
            lines.append(f"- {asset}: {desc}")
        lines.append("")

    lines.extend([
        "## Interpretation",
        "",
        "- If event-bar acceptance features are more stable than broad pre-event context, the tradable edge may come from filtering breaks by acceptance quality.",
        "- If even event-bar features remain weak, the more robust research path is likely direct fade/reversion modeling after a break.",
        "- `break_acceptance_summary.csv` stores the raw event-bar discriminator table.",
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    rows = []
    print("=" * 70)
    print("Break Acceptance / Rejection Research")
    print("=" * 70)

    for asset, filename in ASSETS.items():
        data = build_event_frame(load_asset(os.path.join(BASE_DIR, filename)))
        events = range_break_events(data)
        print(f"[{asset}] total events={len(events):,}")
        for direction in ("up", "down"):
            out = summarize_direction(asset, direction, data, events)
            if not out:
                print(f"  {direction}: insufficient groups")
                continue
            print(f"  {direction}: success={out[0]['n_success']} failure={out[0]['n_failure']}")
            rows.extend(out)

    if not rows:
        raise RuntimeError("No summary rows produced.")

    summary = pd.DataFrame(rows)
    write_report(summary)
    print(f"[REPORT] {REPORT_PATH}")
    print(f"[CSV]    {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
