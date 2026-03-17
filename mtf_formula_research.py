"""
Research an interpretable multi-timeframe break acceptance formula.

Goal:
  Produce a simple score for 15m range breaks using:
    - 15m event-bar quality
    - 1h context
    - 4h context

Model:
  L2-regularized logistic regression implemented with numpy.
  Leave-one-asset-out evaluation for cross-asset robustness.
"""

import os

import numpy as np
import pandas as pd

from research import BASE_DIR, compute_atr
from breakout_structure_research import ASSETS, load_asset
from break_definition_research import range_break_events
from failed_break_research import ATR_MOVE_THRESHOLD, OUTCOME_HORIZON, outcome_label
from htf_context_research import resample_ohlcv, find_pivots, rolling_poc_proxy


REPORT_PATH = os.path.join(BASE_DIR, "mtf_formula_report.md")
DATASET_CSV = os.path.join(BASE_DIR, "mtf_formula_dataset.csv")
COEF_CSV = os.path.join(BASE_DIR, "mtf_formula_coefficients.csv")

TF_15M = [
    "f15_break_strength",
    "f15_bar_return_atr",
    "f15_body_frac",
    "f15_close_extreme",
    "f15_neg_rejection_wick",
    "f15_range_expansion",
    "f15_vol_ratio",
]
TF_1H = [
    "f1h_trend_align",
    "f1h_pivot_proximity",
    "f1h_poc_proximity",
    "f1h_fib_proximity",
]
TF_4H = [
    "f4h_trend_align",
    "f4h_pivot_proximity",
    "f4h_poc_proximity",
    "f4h_fib_proximity",
]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-9] = 1.0
    return (X - mean) / std, mean, std


def standardize_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    std = std.copy()
    std[std < 1e-9] = 1.0
    return (X - mean) / std


def fit_logistic(X: np.ndarray, y: np.ndarray, lr: float = 0.05, n_iter: int = 1500, reg: float = 1e-3) -> tuple[np.ndarray, float]:
    n, m = X.shape
    w = np.zeros(m)
    b = 0.0
    for _ in range(n_iter):
        z = X @ w + b
        p = sigmoid(z)
        err = p - y
        grad_w = (X.T @ err) / n + reg * w
        grad_b = err.mean()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def auc_score(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    pos = y.sum()
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return np.nan
    ranks = pd.Series(score).rank(method="average").to_numpy()
    auc = (ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(auc)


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

    swing_hi = pd.Series(last_ph, index=htf.index)
    swing_lo = pd.Series(last_pl, index=htf.index)
    span = (swing_hi - swing_lo).abs()
    base = np.minimum(swing_hi, swing_lo)
    htf["fib_382"] = base + 0.382 * span
    htf["fib_500"] = base + 0.500 * span
    htf["fib_618"] = base + 0.618 * span
    cols = [
        "ema20",
        "ema50",
        "last_pivot_high",
        "last_pivot_low",
        "poc_proxy",
        "fib_382",
        "fib_500",
        "fib_618",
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

    cols = [
        "ema20",
        "ema50",
        "last_pivot_high",
        "last_pivot_low",
        "poc_proxy",
        "fib_382",
        "fib_500",
        "fib_618",
    ]
    ren = {c: f"{prefix}_{c}" for c in cols}
    return merged.rename(columns=ren)


def build_event_base(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    atr = compute_atr(data, 14)
    prev_high = data["high"].shift(1).rolling(20, min_periods=20).max()
    prev_low = data["low"].shift(1).rolling(20, min_periods=20).min()
    bar_range = (data["high"] - data["low"]).replace(0, np.nan)
    vol_ma = data["volume"].rolling(20, min_periods=20).mean()
    data["atr_px"] = atr
    data["atr_pct"] = atr / (data["close"] + 1e-9)
    data["prev_high_15m"] = prev_high
    data["prev_low_15m"] = prev_low
    data["bar_range"] = bar_range
    data["vol_ratio_15m_raw"] = data["volume"] / (vol_ma + 1e-9)
    data[f"fwd_ret_{OUTCOME_HORIZON}"] = data["close"].shift(-OUTCOME_HORIZON) / data["close"] - 1.0
    return data


def directionalize_features(frame: pd.DataFrame, direction: str) -> pd.DataFrame:
    out = frame.copy()
    atr_px = out["atr_px"] + 1e-9

    if direction == "up":
        out["f15_break_strength"] = (out["close"] - out["prev_high_15m"]) / atr_px
        out["f15_bar_return_atr"] = (out["close"] - out["open"]) / atr_px
        out["f15_close_extreme"] = (out["close"] - out["low"]) / (out["bar_range"] + 1e-9)
        out["f15_neg_rejection_wick"] = -(out["high"] - out["close"]) / (out["bar_range"] + 1e-9)
    else:
        out["f15_break_strength"] = (out["prev_low_15m"] - out["close"]) / atr_px
        out["f15_bar_return_atr"] = (out["open"] - out["close"]) / atr_px
        out["f15_close_extreme"] = (out["high"] - out["close"]) / (out["bar_range"] + 1e-9)
        out["f15_neg_rejection_wick"] = -(out["close"] - out["low"]) / (out["bar_range"] + 1e-9)

    out["f15_body_frac"] = (out["close"] - out["open"]).abs() / (out["bar_range"] + 1e-9)
    out["f15_range_expansion"] = out["bar_range"] / atr_px
    out["f15_vol_ratio"] = out["vol_ratio_15m_raw"]

    for prefix in ("1h", "4h"):
        ema20 = out[f"{prefix}_ema20"]
        ema50 = out[f"{prefix}_ema50"]
        pivot_high = out[f"{prefix}_last_pivot_high"]
        pivot_low = out[f"{prefix}_last_pivot_low"]
        poc = out[f"{prefix}_poc_proxy"]
        fibs = out[[f"{prefix}_fib_382", f"{prefix}_fib_500", f"{prefix}_fib_618"]]

        if direction == "up":
            out[f"f{prefix}_trend_align"] = (ema20 > ema50).astype(float)
            dist_pivot = (pivot_high - out["close"]) / atr_px
        else:
            out[f"f{prefix}_trend_align"] = (ema20 < ema50).astype(float)
            dist_pivot = (out["close"] - pivot_low) / atr_px

        dist_fib = fibs.sub(out["close"], axis=0).abs().min(axis=1) / atr_px
        dist_poc = (out["close"] - poc).abs() / atr_px

        out[f"f{prefix}_pivot_proximity"] = -dist_pivot.abs()
        out[f"f{prefix}_poc_proximity"] = -dist_poc
        out[f"f{prefix}_fib_proximity"] = -dist_fib

    return out


def build_asset_dataset(asset: str, filename: str) -> pd.DataFrame:
    df = load_asset(os.path.join(BASE_DIR, filename))
    base = build_event_base(df)
    ctx_1h = resample_context(df, "1h")
    ctx_4h = resample_context(df, "4h")
    merged = align_context(base, ctx_1h, "1h")
    merged = align_context(merged, ctx_4h, "4h")
    events = range_break_events(merged)

    rows = []
    for direction in ("up", "down"):
        sub = events[events["direction"] == direction]
        if len(sub) == 0:
            continue
        frame = merged.iloc[sub["bar"].to_numpy()].copy()
        frame = directionalize_features(frame, direction)
        frame["label_raw"] = outcome_label(frame, direction)
        frame = frame[frame["label_raw"].isin(["success", "failure"])].copy()
        if len(frame) == 0:
            continue
        frame["asset"] = asset
        frame["direction"] = direction
        frame["y_success"] = (frame["label_raw"] == "success").astype(int)
        rows.append(frame)

    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, axis=0).reset_index().rename(columns={"index": "timestamp"})
    keep = ["asset", "timestamp", "direction", "y_success"] + TF_15M + TF_1H + TF_4H
    return out[keep].dropna().copy()


def evaluate_feature_set(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    rows = []
    coef_rows = []
    assets = sorted(df["asset"].unique())
    for test_asset in assets:
        train = df[df["asset"] != test_asset].copy()
        test = df[df["asset"] == test_asset].copy()
        X_train = train[features].to_numpy(dtype=float)
        y_train = train["y_success"].to_numpy(dtype=float)
        X_test = test[features].to_numpy(dtype=float)
        y_test = test["y_success"].to_numpy(dtype=float)

        X_train_z, mean, std = standardize_fit(X_train)
        X_test_z = standardize_apply(X_test, mean, std)
        w, b = fit_logistic(X_train_z, y_train)
        p_test = sigmoid(X_test_z @ w + b)
        auc = auc_score(y_test, p_test)

        q_hi = np.quantile(p_test, 0.8)
        q_lo = np.quantile(p_test, 0.2)
        hi_success = float(y_test[p_test >= q_hi].mean() * 100.0)
        lo_success = float(y_test[p_test <= q_lo].mean() * 100.0)

        rows.append({
            "test_asset": test_asset,
            "auc": auc,
            "top20_success_rate": hi_success,
            "bottom20_success_rate": lo_success,
            "n_test": len(test),
        })
        coef_rows.append({
            "test_asset": test_asset,
            "intercept": b,
            **{feat: coef for feat, coef in zip(features, w)}
        })

    return pd.DataFrame(rows), coef_rows


def stable_feature_selection(df: pd.DataFrame, candidate_features: list[str], threshold: float = 0.03) -> list[str]:
    assets = sorted(df["asset"].unique())
    signed = {f: [] for f in candidate_features}
    for test_asset in assets:
        train = df[df["asset"] != test_asset].copy()
        X = train[candidate_features].to_numpy(dtype=float)
        y = train["y_success"].to_numpy(dtype=float)
        Xz, _, _ = standardize_fit(X)
        w, _ = fit_logistic(Xz, y)
        for feat, coef in zip(candidate_features, w):
            signed[feat].append(coef)

    chosen = []
    for feat, coefs in signed.items():
        if all(c > 0 for c in coefs) or all(c < 0 for c in coefs):
            if float(np.mean(np.abs(coefs))) >= threshold:
                chosen.append(feat)
    return chosen


def write_report(dataset: pd.DataFrame, eval_tables: dict, final_features: list[str], final_coefs: pd.DataFrame, scaler: pd.DataFrame) -> None:
    lines = [
        "# Multi-Timeframe Break Acceptance Formula",
        "",
        "Generated: 2026-03-16",
        "",
        "## Goal",
        "",
        "- Build one interpretable formula for 15m range breaks.",
        "- Include `1h` and `4h` context, not just 15m event-bar features.",
        "- Optimize for cross-asset robustness across BTC, ETH, ADA.",
        "",
        "## Model Comparison (Leave-One-Asset-Out)",
        "",
    ]

    for label, table in eval_tables.items():
        lines.append(f"### {label}")
        lines.append("")
        mean_auc = table["auc"].mean()
        mean_top = table["top20_success_rate"].mean()
        mean_bot = table["bottom20_success_rate"].mean()
        lines.append(f"- Mean AUC: {mean_auc:.3f}")
        lines.append(f"- Mean top-20% success rate: {mean_top:.1f}%")
        lines.append(f"- Mean bottom-20% success rate: {mean_bot:.1f}%")
        for row in table.itertuples():
            lines.append(
                f"- {row.test_asset}: AUC {row.auc:.3f}, top20 {row.top20_success_rate:.1f}%, "
                f"bottom20 {row.bottom20_success_rate:.1f}%"
            )
        lines.append("")

    lines.extend([
        "## Chosen Formula",
        "",
        "The final score is a logistic regression on standardized features:",
        "",
        "`AcceptanceProb = sigmoid(intercept + sum(weight_i * z(feature_i)))`",
        "",
        "Chosen features:",
    ])
    for feat in final_features:
        lines.append(f"- `{feat}`")

    lines.extend(["", "### Final Coefficients", ""])
    intercept = float(final_coefs["coefficient"].iloc[0])
    lines.append(f"- intercept = {intercept:.4f}")
    for row in final_coefs.iloc[1:].itertuples():
        lines.append(f"- {row.feature}: {row.coefficient:.4f}")

    lines.extend([
        "",
        "### Feature Scaling For z(feature)",
        "",
    ])
    for row in scaler.itertuples():
        lines.append(f"- {row.feature}: z = (x - {row.mean:.6f}) / {row.std:.6f}")

    lines.extend([
        "",
        "## Reading The Formula",
        "",
        "- Positive weights increase the chance that a break is accepted and continues.",
        "- Negative weights increase the chance that the break fails.",
        "- If `1h + 4h` beats `15m only`, then higher-timeframe context is adding real information.",
        "",
        "## Notes",
        "",
        "- This formula is a research score, not a production strategy yet.",
        "- It only predicts `success` vs `failure` for the current event definition: 15m `range_break`.",
        "- `mtf_formula_dataset.csv` stores the event-level training data.",
        "- `mtf_formula_coefficients.csv` stores the final formula and scaler values.",
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    print("=" * 70)
    print("Multi-Timeframe Break Acceptance Formula")
    print("=" * 70)

    datasets = []
    for asset, filename in ASSETS.items():
        df_asset = build_asset_dataset(asset, filename)
        print(f"[{asset}] labeled events={len(df_asset):,}")
        datasets.append(df_asset)
    df = pd.concat(datasets, ignore_index=True)
    df.to_csv(DATASET_CSV, index=False)

    feature_sets = {
        "15m only": TF_15M,
        "15m + 4h": TF_15M + TF_4H,
        "15m + 1h + 4h": TF_15M + TF_1H + TF_4H,
    }

    eval_tables = {}
    for label, feats in feature_sets.items():
        table, _ = evaluate_feature_set(df, feats)
        eval_tables[label] = table
        print(
            f"[{label}] mean AUC={table['auc'].mean():.3f} | "
            f"top20={table['top20_success_rate'].mean():.1f}% | "
            f"bottom20={table['bottom20_success_rate'].mean():.1f}%"
        )

    final_candidates = feature_sets["15m + 1h + 4h"]
    final_features = stable_feature_selection(df, final_candidates, threshold=0.03)
    if not final_features:
        final_features = TF_15M
    print(f"[FINAL FEATURES] {final_features}")

    X = df[final_features].to_numpy(dtype=float)
    y = df["y_success"].to_numpy(dtype=float)
    Xz, mean, std = standardize_fit(X)
    w, b = fit_logistic(Xz, y)

    coef_df = pd.DataFrame(
        [{"feature": "intercept", "coefficient": float(b)}]
        + [{"feature": feat, "coefficient": float(coef)} for feat, coef in zip(final_features, w)]
    )
    scaler_df = pd.DataFrame({"feature": final_features, "mean": mean, "std": std})

    coef_export = coef_df.merge(scaler_df, on="feature", how="left")
    coef_export.to_csv(COEF_CSV, index=False)
    write_report(df, eval_tables, final_features, coef_df, scaler_df)
    print(f"[REPORT] {REPORT_PATH}")
    print(f"[DATA]   {DATASET_CSV}")
    print(f"[COEFS]  {COEF_CSV}")


if __name__ == "__main__":
    main()
