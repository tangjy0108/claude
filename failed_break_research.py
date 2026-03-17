"""
Study successful vs failed range breaks across assets.

Uses the strongest break family found so far: range_break.
"""

import os

import numpy as np
import pandas as pd

from research import BASE_DIR
from breakout_structure_research import ASSETS, add_features, load_asset
from break_definition_research import range_break_events


REPORT_PATH = os.path.join(BASE_DIR, "failed_break_report.md")
SUMMARY_CSV = os.path.join(BASE_DIR, "failed_break_summary.csv")

OUTCOME_HORIZON = 8
ATR_MOVE_THRESHOLD = 0.75
MIN_GROUP = 50

FEATURES = [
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
]


def outcome_label(frame: pd.DataFrame, direction: str) -> pd.Series:
    sign = 1 if direction == "up" else -1
    score = sign * frame[f"fwd_ret_{OUTCOME_HORIZON}"] / (frame["atr_pct"] + 1e-9)
    label = pd.Series("neutral", index=frame.index)
    label[score >= ATR_MOVE_THRESHOLD] = "success"
    label[score <= -ATR_MOVE_THRESHOLD] = "failure"
    return label


def percentile_vs_events(base: pd.Series, subset: pd.Series) -> float:
    b = base.replace([np.inf, -np.inf], np.nan).dropna()
    s = subset.replace([np.inf, -np.inf], np.nan).dropna()
    if len(b) < 30 or len(s) == 0:
        return np.nan
    return float((s.apply(lambda x: (b <= x).mean())).mean() * 100.0)


def summarize_asset_direction(asset: str, direction: str, data: pd.DataFrame, events: pd.DataFrame) -> list[dict]:
    sub = events[events["direction"] == direction].copy()
    if len(sub) == 0:
        return []

    frame = data.iloc[sub["bar"].to_numpy()].copy()
    frame["outcome"] = outcome_label(frame, direction)
    event_only = frame[frame["outcome"].isin(["success", "failure"])].copy()
    if len(event_only) == 0:
        return []

    rows = []
    counts = event_only["outcome"].value_counts().to_dict()
    if counts.get("success", 0) < MIN_GROUP or counts.get("failure", 0) < MIN_GROUP:
        return []

    for feature in FEATURES:
        success_vals = event_only.loc[event_only["outcome"] == "success", feature]
        failure_vals = event_only.loc[event_only["outcome"] == "failure", feature]
        rows.append({
            "asset": asset,
            "direction": direction,
            "feature": feature,
            "success_pct": percentile_vs_events(event_only[feature], success_vals),
            "failure_pct": percentile_vs_events(event_only[feature], failure_vals),
            "success_mean": float(success_vals.mean()),
            "failure_mean": float(failure_vals.mean()),
            "gap_pct": float(percentile_vs_events(event_only[feature], success_vals) - percentile_vs_events(event_only[feature], failure_vals)),
            "n_success": int(counts.get("success", 0)),
            "n_failure": int(counts.get("failure", 0)),
        })
    return rows


def common_discriminators(summary: pd.DataFrame, direction: str) -> list[tuple[str, float, float]]:
    sub = summary[summary["direction"] == direction].copy()
    common = []
    for feature in FEATURES:
        f = sub[sub["feature"] == feature]
        if len(f) != len(ASSETS):
            continue
        success_high = all(f["success_pct"] >= 55)
        success_low = all(f["success_pct"] <= 45)
        failure_high = all(f["failure_pct"] >= 55)
        failure_low = all(f["failure_pct"] <= 45)
        avg_gap = float(f["gap_pct"].mean())
        if success_high and failure_low:
            common.append((feature, avg_gap, float(f["success_pct"].mean())))
        elif success_low and failure_high:
            common.append((feature, avg_gap, float(f["success_pct"].mean())))
    common.sort(key=lambda x: abs(x[1]), reverse=True)
    return common


def write_report(summary: pd.DataFrame) -> None:
    summary.to_csv(SUMMARY_CSV, index=False)
    lines = [
        "# Failed Break vs Successful Break Research",
        "",
        "Generated: 2026-03-13",
        "",
        "## Setup",
        "",
        "- Event family: `range_break`",
        f"- Outcome horizon: {OUTCOME_HORIZON} bars",
        f"- Success threshold: signed move >= {ATR_MOVE_THRESHOLD:.2f} x event ATR%",
        f"- Failure threshold: signed move <= -{ATR_MOVE_THRESHOLD:.2f} x event ATR%",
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
            for feature, gap, success_pct in common:
                tilt = "higher" if gap > 0 else "lower"
                lines.append(
                    f"- `{feature}` tends to be {tilt} for successful {direction} breaks than failed ones "
                    f"(avg percentile gap {gap:.1f})."
                )
        else:
            lines.append(f"- No feature cleanly separated successful and failed {direction} breaks across all three assets.")

        lines.extend(["", "### Per-Asset Strongest Gaps", ""])
        for asset in ASSETS:
            asset_block = block[block["asset"] == asset].copy()
            if len(asset_block) == 0:
                continue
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
        "- If the same features separate successful and failed breaks across BTC, ETH, and ADA, those features are strong candidates for a transferable breakout filter.",
        "- If separation is weak, the better path may be to trade failure/reversion directly instead of trying to predict continuation.",
        "- `failed_break_summary.csv` contains the raw discriminator table for follow-up modeling.",
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    rows = []
    print("=" * 70)
    print("Failed Break vs Successful Break Research")
    print("=" * 70)

    for asset, filename in ASSETS.items():
        data = add_features(load_asset(os.path.join(BASE_DIR, filename)))
        events = range_break_events(data)
        print(f"[{asset}] total events={len(events):,}")
        for direction in ("up", "down"):
            out = summarize_asset_direction(asset, direction, data, events)
            if not out:
                print(f"  {direction}: insufficient success/failure groups")
                continue
            n_success = out[0]["n_success"]
            n_failure = out[0]["n_failure"]
            print(f"  {direction}: success={n_success} failure={n_failure}")
            rows.extend(out)

    if not rows:
        raise RuntimeError("No summary rows produced.")

    summary = pd.DataFrame(rows)
    write_report(summary)
    print(f"[REPORT] {REPORT_PATH}")
    print(f"[CSV]    {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
