"""
Search for a practical event-driven trading rule based on the multi-timeframe formula.

Pipeline:
  1. Build event features on BTC/ETH/ADA.
  2. Fit one interpretable acceptance formula on TRAIN.
  3. Search tradable rule variants on VAL:
       - continuation vs fade
       - up/down/both
       - threshold
       - holding horizon
  4. Evaluate surviving candidates on TEST and BLIND.
"""

import math
import os

import numpy as np
import pandas as pd

from research import BASE_DIR
from breakout_structure_research import ASSETS, load_asset
from mtf_formula_research import (
    TF_15M,
    TF_1H,
    TF_4H,
    build_asset_dataset,
    fit_logistic,
    sigmoid,
    stable_feature_selection,
    standardize_apply,
    standardize_fit,
)


REPORT_PATH = os.path.join(BASE_DIR, "tradable_formula_report.md")
CANDIDATES_CSV = os.path.join(BASE_DIR, "tradable_formula_candidates.csv")
FORMULA_CSV = os.path.join(BASE_DIR, "tradable_formula_final.csv")

FEE_RATE = 0.0005
SLIP_RATE = 0.0005

TRAIN_END = pd.Timestamp("2021-12-31 23:59:59")
VAL_END = pd.Timestamp("2023-12-31 23:59:59")
TEST_END = pd.Timestamp("2024-12-31 23:59:59")


def add_splits(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])
    split = np.where(
        ts <= TRAIN_END,
        "train",
        np.where(ts <= VAL_END, "val", np.where(ts <= TEST_END, "test", "blind")),
    )
    out["split"] = split
    return out


def apply_formula(df: pd.DataFrame, features: list[str], mean: np.ndarray, std: np.ndarray, w: np.ndarray, b: float) -> pd.DataFrame:
    out = df.copy()
    X = out[features].to_numpy(dtype=float)
    Xz = standardize_apply(X, mean, std)
    out["accept_prob"] = sigmoid(Xz @ w + b)
    return out


def side_allowed(mode: str, direction: str) -> bool:
    if mode.endswith("_both"):
        return True
    if mode.endswith("_up"):
        return direction == "up"
    if mode.endswith("_down"):
        return direction == "down"
    return False


def is_fade(mode: str) -> bool:
    return mode.startswith("fade")


def is_cont(mode: str) -> bool:
    return mode.startswith("cont")


def trade_direction(event_direction: str, mode: str) -> int:
    event_sign = 1 if event_direction == "up" else -1
    if is_cont(mode):
        return event_sign
    if is_fade(mode):
        return -event_sign
    raise ValueError(mode)


def threshold_pass(prob: float, mode: str, threshold: float) -> bool:
    if is_cont(mode):
        return prob >= threshold
    if is_fade(mode):
        return prob <= threshold
    return False


def compute_metrics(trades: list[dict], split_start: pd.Timestamp, split_end: pd.Timestamp) -> dict:
    if not trades:
        return {
            "n_trades": 0,
            "total_return": 0.0,
            "ann_return": 0.0,
            "max_dd": 0.0,
            "win_rate": 0.0,
            "avg_trade": 0.0,
            "profit_factor": 0.0,
            "trade_sharpe": 0.0,
        }

    rets = np.array([t["ret"] for t in trades], dtype=float)
    equity = np.cumprod(1.0 + rets)
    peak = np.maximum.accumulate(np.r_[1.0, equity])
    curve = np.r_[1.0, equity]
    dd = curve / peak - 1.0
    total_return = float(equity[-1] - 1.0)
    years = max((split_end - split_start).days / 365.25, 1 / 365.25)
    ann_return = float((equity[-1] ** (1.0 / years) - 1.0) if equity[-1] > 0 else -1.0)
    pos = rets[rets > 0].sum()
    neg = -rets[rets < 0].sum()
    profit_factor = float(pos / neg) if neg > 1e-12 else float("inf")
    trade_freq = len(rets) / years
    sharpe = 0.0
    if rets.std() > 1e-9:
        sharpe = float(rets.mean() / rets.std() * math.sqrt(trade_freq))
    return {
        "n_trades": int(len(rets)),
        "total_return": total_return,
        "ann_return": ann_return,
        "max_dd": float(dd.min()),
        "win_rate": float((rets > 0).mean()),
        "avg_trade": float(rets.mean()),
        "profit_factor": profit_factor,
        "trade_sharpe": sharpe,
    }


def backtest_asset(
    raw_df: pd.DataFrame,
    events: pd.DataFrame,
    split_name: str,
    mode: str,
    threshold: float,
    hold_bars: int,
) -> dict:
    ts_to_idx = {ts: i for i, ts in enumerate(raw_df.index)}
    opens = raw_df["open"].to_numpy()
    rows = events[events["split"] == split_name].sort_values("timestamp")
    trades = []
    busy_until = -1

    for row in rows.itertuples():
        if not side_allowed(mode, row.direction):
            continue
        if not threshold_pass(row.accept_prob, mode, threshold):
            continue
        bar = ts_to_idx.get(pd.Timestamp(row.timestamp))
        if bar is None:
            continue
        entry_idx = bar + 1
        exit_idx = entry_idx + hold_bars
        if entry_idx <= busy_until or exit_idx >= len(raw_df):
            continue

        direction = trade_direction(row.direction, mode)
        raw_entry = opens[entry_idx]
        raw_exit = opens[exit_idx]
        if raw_entry <= 0 or raw_exit <= 0:
            continue

        entry = raw_entry * (1.0 + direction * SLIP_RATE)
        exitp = raw_exit * (1.0 - direction * SLIP_RATE)
        ret = direction * ((exitp - entry) / entry) - 2.0 * FEE_RATE
        trades.append({
            "entry_ts": raw_df.index[entry_idx],
            "exit_ts": raw_df.index[exit_idx],
            "ret": ret,
        })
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
    raw_map: dict[str, pd.DataFrame],
    scored_df: pd.DataFrame,
    split_name: str,
    mode: str,
    threshold: float,
    hold_bars: int,
) -> dict:
    asset_metrics = {}
    for asset, raw_df in raw_map.items():
        events = scored_df[scored_df["asset"] == asset].copy()
        asset_metrics[asset] = backtest_asset(raw_df, events, split_name, mode, threshold, hold_bars)

    mean_metrics = {}
    for key in ["n_trades", "total_return", "ann_return", "max_dd", "win_rate", "avg_trade", "profit_factor", "trade_sharpe"]:
        vals = [m[key] for m in asset_metrics.values()]
        finite = [v for v in vals if np.isfinite(v)]
        mean_metrics[key] = float(np.mean(finite)) if finite else float("nan")
    min_ann = float(min(m["ann_return"] for m in asset_metrics.values()))
    min_trades = int(min(m["n_trades"] for m in asset_metrics.values()))
    max_dd_worst = float(min(m["max_dd"] for m in asset_metrics.values()))
    mean_metrics["min_asset_ann_return"] = min_ann
    mean_metrics["min_asset_trades"] = min_trades
    mean_metrics["worst_asset_dd"] = max_dd_worst
    mean_metrics["per_asset"] = asset_metrics
    return mean_metrics


def candidate_score(metrics: dict) -> float:
    return (
        metrics["ann_return"] * 1.5
        + metrics["trade_sharpe"] * 0.25
        + metrics["avg_trade"] * 40.0
        + metrics["win_rate"] * 0.25
        + metrics["min_asset_ann_return"] * 0.75
        + metrics["worst_asset_dd"] * 0.5
    )


def write_report(
    features: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    w: np.ndarray,
    b: float,
    val_ranked: pd.DataFrame,
    chosen: pd.Series | None,
) -> None:
    lines = [
        "# Tradable Formula Search",
        "",
        "Generated: 2026-03-16",
        "",
        "## Goal",
        "",
        "- Search for a formula that survives practical event-trading backtests, not just classification.",
        f"- Costs assumed: fee {FEE_RATE:.4%} per side + slippage {SLIP_RATE:.4%} per side.",
        "- Strategy family: 15m range-break events traded on next-bar open, fixed time exit.",
        "",
        "## Formula Used For Search",
        "",
        "`AcceptanceProb = sigmoid(intercept + sum(weight_i * z(feature_i)))`",
        "",
        f"- intercept = {b:.4f}",
    ]
    for feat, coef, mu, s in zip(features, w, mean, std):
        lines.append(f"- {feat}: weight {coef:.4f}, z = (x - {mu:.6f}) / {s:.6f}")

    lines.extend(["", "## Best Validation Candidates", ""])
    for row in val_ranked.head(10).itertuples():
        lines.append(
            f"- {row.mode} | thr {row.threshold:.3f} | hold {int(row.hold_bars)} | "
            f"val ann {row.val_ann_return:.1%} | val sharpe {row.val_trade_sharpe:.2f} | "
            f"test ann {row.test_ann_return:.1%} | blind ann {row.blind_ann_return:.1%}"
        )

    lines.extend(["", "## Selection", ""])
    if chosen is None:
        lines.append("- No candidate cleared the practical filters on validation, test, and blind. No tradable formula is being recommended yet.")
    else:
        lines.append(
            f"- Chosen candidate: `{chosen['mode']}` with threshold `{chosen['threshold']:.3f}` and hold `{int(chosen['hold_bars'])}` bars."
        )
        lines.append(
            f"- Validation: ann {chosen['val_ann_return']:.1%}, win {chosen['val_win_rate']:.1%}, avg trade {chosen['val_avg_trade']:.3%}"
        )
        lines.append(
            f"- Test: ann {chosen['test_ann_return']:.1%}, win {chosen['test_win_rate']:.1%}, avg trade {chosen['test_avg_trade']:.3%}"
        )
        lines.append(
            f"- Blind: ann {chosen['blind_ann_return']:.1%}, win {chosen['blind_win_rate']:.1%}, avg trade {chosen['blind_avg_trade']:.3%}"
        )

    lines.extend([
        "",
        "## Notes",
        "",
        "- A candidate is only acceptable if it stays positive after costs across validation, test, and blind windows.",
        "- `tradable_formula_candidates.csv` stores the searched rules and out-of-sample metrics.",
        "- `tradable_formula_final.csv` stores the search formula itself.",
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    print("=" * 70)
    print("Tradable Formula Search")
    print("=" * 70)

    dataset_parts = []
    raw_map = {}
    for asset, filename in ASSETS.items():
        raw = load_asset(os.path.join(BASE_DIR, filename))
        raw_map[asset] = raw
        ds = build_asset_dataset(asset, filename)
        dataset_parts.append(ds)
        print(f"[{asset}] events={len(ds):,}")

    df = pd.concat(dataset_parts, ignore_index=True)
    df = add_splits(df)

    candidate_features = TF_15M + TF_1H + TF_4H
    train_df = df[df["split"] == "train"].copy()
    features = stable_feature_selection(train_df, candidate_features, threshold=0.03)
    if not features:
        features = [
            "f15_break_strength",
            "f15_bar_return_atr",
            "f15_range_expansion",
            "f15_vol_ratio",
            "f1h_pivot_proximity",
            "f1h_poc_proximity",
            "f4h_trend_align",
        ]
    print(f"[FORMULA FEATURES] {features}")

    X_train = train_df[features].to_numpy(dtype=float)
    y_train = train_df["y_success"].to_numpy(dtype=float)
    X_train_z, mean, std = standardize_fit(X_train)
    w, b = fit_logistic(X_train_z, y_train)

    scored = apply_formula(df, features, mean, std, w, b)

    modes = ["cont_both", "cont_up", "cont_down", "fade_both", "fade_up", "fade_down"]
    holds = [4, 8, 12, 16, 24]
    thresholds = {
        "cont": [0.52, 0.55, 0.58, 0.60, 0.62],
        "fade": [0.48, 0.45, 0.42, 0.40, 0.38],
    }

    rows = []
    for mode in modes:
        grid = thresholds["fade"] if is_fade(mode) else thresholds["cont"]
        for thr in grid:
            for hold in holds:
                val_m = aggregate_split(raw_map, scored, "val", mode, thr, hold)
                test_m = aggregate_split(raw_map, scored, "test", mode, thr, hold)
                blind_m = aggregate_split(raw_map, scored, "blind", mode, thr, hold)
                rows.append({
                    "mode": mode,
                    "threshold": thr,
                    "hold_bars": hold,
                    "val_score": candidate_score(val_m),
                    "val_ann_return": val_m["ann_return"],
                    "val_trade_sharpe": val_m["trade_sharpe"],
                    "val_avg_trade": val_m["avg_trade"],
                    "val_win_rate": val_m["win_rate"],
                    "val_min_asset_ann": val_m["min_asset_ann_return"],
                    "val_min_asset_trades": val_m["min_asset_trades"],
                    "test_ann_return": test_m["ann_return"],
                    "test_trade_sharpe": test_m["trade_sharpe"],
                    "test_avg_trade": test_m["avg_trade"],
                    "test_win_rate": test_m["win_rate"],
                    "test_min_asset_ann": test_m["min_asset_ann_return"],
                    "blind_ann_return": blind_m["ann_return"],
                    "blind_trade_sharpe": blind_m["trade_sharpe"],
                    "blind_avg_trade": blind_m["avg_trade"],
                    "blind_win_rate": blind_m["win_rate"],
                    "blind_min_asset_ann": blind_m["min_asset_ann_return"],
                })

    candidates = pd.DataFrame(rows).sort_values("val_score", ascending=False).reset_index(drop=True)
    candidates.to_csv(CANDIDATES_CSV, index=False)

    survivors = candidates[
        (candidates["val_ann_return"] > 0.00)
        & (candidates["test_ann_return"] > 0.00)
        & (candidates["blind_ann_return"] > 0.00)
        & (candidates["val_avg_trade"] > 0.0002)
        & (candidates["test_avg_trade"] > 0.0001)
        & (candidates["blind_avg_trade"] > 0.0001)
        & (candidates["val_min_asset_ann"] > -0.10)
        & (candidates["test_min_asset_ann"] > -0.15)
        & (candidates["blind_min_asset_ann"] > -0.15)
    ].copy()

    chosen = survivors.iloc[0] if len(survivors) else None

    formula_df = pd.DataFrame(
        [{"feature": "intercept", "coefficient": float(b), "mean": np.nan, "std": np.nan}]
        + [
            {"feature": feat, "coefficient": float(coef), "mean": float(mu), "std": float(sd)}
            for feat, coef, mu, sd in zip(features, w, mean, std)
        ]
    )
    formula_df.to_csv(FORMULA_CSV, index=False)
    write_report(features, mean, std, w, b, candidates, chosen)

    print(f"[VAL TOP] {candidates.iloc[0]['mode']} thr={candidates.iloc[0]['threshold']:.3f} hold={int(candidates.iloc[0]['hold_bars'])}")
    if chosen is None:
        print("[RESULT] No survivor passed practical filters.")
    else:
        print(f"[RESULT] Chosen {chosen['mode']} thr={chosen['threshold']:.3f} hold={int(chosen['hold_bars'])}")
    print(f"[REPORT] {REPORT_PATH}")
    print(f"[CANDS]  {CANDIDATES_CSV}")
    print(f"[FORM]   {FORMULA_CSV}")


if __name__ == "__main__":
    main()
