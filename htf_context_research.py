"""
Higher-timeframe context research for 15m failed/successful range breaks.

Adds 4H context features:
  - trend alignment
  - distance to 4H range extremes
  - distance to 4H pivot support/resistance
  - distance to 4H Fibonacci retracement cluster
  - distance to 4H rolling volume-by-price POC proxy
"""

import os

import numpy as np
import pandas as pd

from research import BASE_DIR, compute_atr
from breakout_structure_research import ASSETS, load_asset
from break_definition_research import range_break_events
from failed_break_research import ATR_MOVE_THRESHOLD, OUTCOME_HORIZON, outcome_label


REPORT_PATH = os.path.join(BASE_DIR, "htf_context_report.md")
SUMMARY_CSV = os.path.join(BASE_DIR, "htf_context_summary.csv")

HTF_RULE = "4h"
HTF_RANGE_BARS = 20
HTF_PIVOT_LOOKBACK = 3
POC_WINDOW = 30
POC_BINS = 24
MIN_GROUP = 50


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = pd.DataFrame()
    out["open"] = df["open"].resample(rule).first()
    out["high"] = df["high"].resample(rule).max()
    out["low"] = df["low"].resample(rule).min()
    out["close"] = df["close"].resample(rule).last()
    out["volume"] = df["volume"].resample(rule).sum()
    return out.dropna().copy()


def find_pivots(df: pd.DataFrame, lookback: int = 3) -> tuple[np.ndarray, np.ndarray]:
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    n = len(df)
    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    for i in range(lookback, n - lookback):
        if highs[i] == highs[i - lookback: i + lookback + 1].max():
            ph[i] = highs[i]
        if lows[i] == lows[i - lookback: i + lookback + 1].min():
            pl[i] = lows[i]
    return ph, pl


def rolling_poc_proxy(df: pd.DataFrame, window: int = POC_WINDOW, bins: int = POC_BINS) -> pd.Series:
    typical = ((df["high"] + df["low"] + df["close"]) / 3.0).to_numpy()
    vol = df["volume"].to_numpy()
    lows = df["low"].to_numpy()
    highs = df["high"].to_numpy()
    out = np.full(len(df), np.nan)

    for i in range(window - 1, len(df)):
        lo = lows[i - window + 1: i + 1].min()
        hi = highs[i - window + 1: i + 1].max()
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            continue
        edges = np.linspace(lo, hi, bins + 1)
        bucket = np.zeros(bins)
        prices = typical[i - window + 1: i + 1]
        vols = vol[i - window + 1: i + 1]
        idx = np.clip(np.digitize(prices, edges) - 1, 0, bins - 1)
        for j, b in enumerate(idx):
            bucket[b] += vols[j]
        best = int(bucket.argmax())
        out[i] = 0.5 * (edges[best] + edges[best + 1])

    return pd.Series(out, index=df.index)


def build_htf_context(df_15m: pd.DataFrame) -> pd.DataFrame:
    htf = resample_ohlcv(df_15m, HTF_RULE)
    htf["ema20"] = htf["close"].ewm(span=20, adjust=False).mean()
    htf["ema50"] = htf["close"].ewm(span=50, adjust=False).mean()
    htf["range_high"] = htf["high"].shift(1).rolling(HTF_RANGE_BARS, min_periods=HTF_RANGE_BARS).max()
    htf["range_low"] = htf["low"].shift(1).rolling(HTF_RANGE_BARS, min_periods=HTF_RANGE_BARS).min()
    htf["range_mid"] = 0.5 * (htf["range_high"] + htf["range_low"])

    span = htf["range_high"] - htf["range_low"]
    htf["fib_382"] = htf["range_low"] + 0.382 * span
    htf["fib_500"] = htf["range_low"] + 0.500 * span
    htf["fib_618"] = htf["range_low"] + 0.618 * span

    ph, pl = find_pivots(htf, HTF_PIVOT_LOOKBACK)
    last_ph = np.full(len(htf), np.nan)
    last_pl = np.full(len(htf), np.nan)
    cur_h = np.nan
    cur_l = np.nan
    for i in range(len(htf)):
        confirmed = i - HTF_PIVOT_LOOKBACK
        if confirmed >= 0 and not np.isnan(ph[confirmed]):
            cur_h = ph[confirmed]
        if confirmed >= 0 and not np.isnan(pl[confirmed]):
            cur_l = pl[confirmed]
        last_ph[i] = cur_h
        last_pl[i] = cur_l
    htf["last_pivot_high"] = last_ph
    htf["last_pivot_low"] = last_pl
    htf["poc_proxy"] = rolling_poc_proxy(htf)

    cols = [
        "ema20",
        "ema50",
        "range_high",
        "range_low",
        "range_mid",
        "fib_382",
        "fib_500",
        "fib_618",
        "last_pivot_high",
        "last_pivot_low",
        "poc_proxy",
    ]
    return htf[cols].dropna(how="all")


def build_event_frame(df_15m: pd.DataFrame) -> pd.DataFrame:
    data = df_15m.copy()
    atr = compute_atr(data, 14)
    data["atr_pct"] = atr / (data["close"] + 1e-9)
    data[f"fwd_ret_{OUTCOME_HORIZON}"] = data["close"].shift(-OUTCOME_HORIZON) / data["close"] - 1.0
    return data


def align_context(df_15m: pd.DataFrame, htf_ctx: pd.DataFrame) -> pd.DataFrame:
    left = df_15m.reset_index()
    right = htf_ctx.reset_index()
    left = left.rename(columns={left.columns[0]: "timestamp"})
    right = right.rename(columns={right.columns[0]: "htf_timestamp"})
    merged = pd.merge_asof(
        left.sort_values("timestamp"),
        right.sort_values("htf_timestamp"),
        left_on="timestamp",
        right_on="htf_timestamp",
        direction="backward",
    )
    merged = merged.set_index("timestamp")
    return merged


def directional_features(frame: pd.DataFrame, direction: str) -> pd.DataFrame:
    out = frame.copy()
    atr_px = out["atr_pct"] * out["close"] + 1e-9

    if direction == "up":
        out["trend_align"] = (out["ema20"] > out["ema50"]).astype(float)
        out["dist_range_break_side_atr"] = (out["range_high"] - out["close"]) / atr_px
        out["dist_opposing_range_side_atr"] = (out["close"] - out["range_low"]) / atr_px
        out["dist_pivot_barrier_atr"] = (out["last_pivot_high"] - out["close"]) / atr_px
    else:
        out["trend_align"] = (out["ema20"] < out["ema50"]).astype(float)
        out["dist_range_break_side_atr"] = (out["close"] - out["range_low"]) / atr_px
        out["dist_opposing_range_side_atr"] = (out["range_high"] - out["close"]) / atr_px
        out["dist_pivot_barrier_atr"] = (out["close"] - out["last_pivot_low"]) / atr_px

    fibs = out[["fib_382", "fib_500", "fib_618"]]
    out["dist_nearest_fib_atr"] = fibs.sub(out["close"], axis=0).abs().min(axis=1) / atr_px
    out["dist_poc_atr"] = (out["close"] - out["poc_proxy"]).abs() / atr_px
    out["in_fib_cluster"] = (out["dist_nearest_fib_atr"] <= 1.0).astype(float)
    out["near_poc"] = (out["dist_poc_atr"] <= 1.0).astype(float)
    out["near_pivot_barrier"] = (out["dist_pivot_barrier_atr"].abs() <= 1.0).astype(float)
    out["range_extension"] = out["dist_range_break_side_atr"]
    return out


def summarize_direction(asset: str, direction: str, frame: pd.DataFrame, events: pd.DataFrame) -> list[dict]:
    sub = events[events["direction"] == direction].copy()
    if len(sub) == 0:
        return []

    event_frame = frame.iloc[sub["bar"].to_numpy()].copy()
    event_frame = directional_features(event_frame, direction)
    event_frame["outcome"] = outcome_label(event_frame, direction)
    event_frame = event_frame[event_frame["outcome"].isin(["success", "failure"])].copy()
    counts = event_frame["outcome"].value_counts().to_dict()
    if counts.get("success", 0) < MIN_GROUP or counts.get("failure", 0) < MIN_GROUP:
        return []

    features = [
        "trend_align",
        "range_extension",
        "dist_opposing_range_side_atr",
        "dist_pivot_barrier_atr",
        "dist_nearest_fib_atr",
        "dist_poc_atr",
        "in_fib_cluster",
        "near_poc",
        "near_pivot_barrier",
    ]
    rows = []
    for feat in features:
        s = event_frame.loc[event_frame["outcome"] == "success", feat]
        f = event_frame.loc[event_frame["outcome"] == "failure", feat]
        rows.append({
            "asset": asset,
            "direction": direction,
            "feature": feat,
            "success_mean": float(s.mean()),
            "failure_mean": float(f.mean()),
            "gap": float(s.mean() - f.mean()),
            "n_success": int(counts.get("success", 0)),
            "n_failure": int(counts.get("failure", 0)),
        })
    return rows


def common_features(summary: pd.DataFrame, direction: str) -> list[tuple[str, float]]:
    sub = summary[summary["direction"] == direction]
    feats = []
    for feat in sorted(sub["feature"].unique()):
        block = sub[sub["feature"] == feat]
        if len(block) != len(ASSETS):
            continue
        if all(block["gap"] > 0) or all(block["gap"] < 0):
            feats.append((feat, float(block["gap"].mean())))
    feats.sort(key=lambda x: abs(x[1]), reverse=True)
    return feats


def write_report(summary: pd.DataFrame) -> None:
    summary.to_csv(SUMMARY_CSV, index=False)
    lines = [
        "# Higher-Timeframe Context Research",
        "",
        "Generated: 2026-03-16",
        "",
        "## Setup",
        "",
        "- 15m event family: `range_break`",
        f"- Outcome horizon: {OUTCOME_HORIZON} bars",
        f"- Success/failure threshold: {ATR_MOVE_THRESHOLD:.2f} x ATR%",
        f"- Higher timeframe: {HTF_RULE}",
        "- HTF context: trend alignment, support/resistance pivots, Fibonacci retracement cluster, rolling POC proxy",
        "- Note: `POC proxy` is an OHLCV approximation of a volume-by-price dense zone, not true exchange position data.",
        "",
    ]

    for direction in ("up", "down"):
        block = summary[summary["direction"] == direction]
        lines.extend([f"## {direction}", ""])
        count_rows = block[["asset", "n_success", "n_failure"]].drop_duplicates()
        for _, row in count_rows.iterrows():
            lines.append(f"- {row['asset']}: success {int(row['n_success'])}, failure {int(row['n_failure'])}")

        lines.extend(["", "### Common Cross-Asset HTF Features", ""])
        common = common_features(summary, direction)
        if common:
            for feat, gap in common:
                tilt = "higher" if gap > 0 else "lower"
                lines.append(f"- `{feat}` is consistently {tilt} for successful {direction} breaks across assets (avg gap {gap:.3f}).")
        else:
            lines.append(f"- No HTF context feature had consistent sign across all three assets for {direction} breaks.")

        lines.extend(["", "### Per-Asset Strongest Gaps", ""])
        for asset in ASSETS:
            asset_block = block[block["asset"] == asset].copy()
            top = asset_block.reindex(asset_block["gap"].abs().sort_values(ascending=False).index).head(5)
            desc = ", ".join(
                f"{r.feature} (succ {r.success_mean:.3f} vs fail {r.failure_mean:.3f})"
                for r in top.itertuples()
            )
            lines.append(f"- {asset}: {desc}")
        lines.append("")

    lines.extend([
        "## Interpretation",
        "",
        "- This study tests whether `big timeframe first, 15m second` adds information to break quality classification.",
        "- If successful breaks align with HTF trend and occur away from opposing HTF barriers, that supports a continuation framework.",
        "- If failed breaks cluster near HTF pivots, fib clusters, or POC zones, that supports a fade-after-failed-break framework.",
        "- `htf_context_summary.csv` stores the raw context-gap table for follow-up modeling.",
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    rows = []
    print("=" * 70)
    print("Higher-Timeframe Context Research")
    print("=" * 70)

    for asset, filename in ASSETS.items():
        df_15m = load_asset(os.path.join(BASE_DIR, filename))
        frame = build_event_frame(df_15m)
        htf_ctx = build_htf_context(df_15m)
        frame = align_context(frame, htf_ctx)
        events = range_break_events(frame)
        print(f"[{asset}] total events={len(events):,}")
        for direction in ("up", "down"):
            out = summarize_direction(asset, direction, frame, events)
            if not out:
                print(f"  {direction}: insufficient groups")
                continue
            print(f"  {direction}: success={out[0]['n_success']} failure={out[0]['n_failure']}")
            rows.extend(out)

    if not rows:
        raise RuntimeError("No rows produced.")

    summary = pd.DataFrame(rows)
    write_report(summary)
    print(f"[REPORT] {REPORT_PATH}")
    print(f"[CSV]    {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
