"""
Search side-specific tradable formulas.

Instead of one shared model for all break directions and trade styles,
train separate formulas for:
  - cont_up
  - cont_down
  - fade_up
  - fade_down
"""

import os

import numpy as np
import pandas as pd

from research import BASE_DIR
from breakout_structure_research import ASSETS, load_asset
from mtf_formula_research import TF_15M, TF_1H, TF_4H, build_asset_dataset, fit_logistic, sigmoid, stable_feature_selection, standardize_apply, standardize_fit
from tradable_formula_search import (
    TRAIN_END,
    VAL_END,
    TEST_END,
    aggregate_split,
    candidate_score,
    add_splits,
    is_cont,
)


REPORT_PATH = os.path.join(BASE_DIR, "specialized_formula_report.md")
RESULTS_CSV = os.path.join(BASE_DIR, "specialized_formula_candidates.csv")


def apply_formula(df: pd.DataFrame, features: list[str], mean: np.ndarray, std: np.ndarray, w: np.ndarray, b: float) -> pd.DataFrame:
    out = df.copy()
    X = out[features].to_numpy(dtype=float)
    Xz = standardize_apply(X, mean, std)
    out["accept_prob"] = sigmoid(Xz @ w + b)
    return out


def side_target(mode: str, df: pd.DataFrame) -> pd.Series:
    if is_cont(mode):
        return df["y_success"].astype(float)
    return 1.0 - df["y_success"].astype(float)


def side_direction(mode: str) -> str:
    return mode.split("_")[1]


def main() -> None:
    print("=" * 70)
    print("Specialized Formula Search")
    print("=" * 70)

    raw_map = {}
    parts = []
    for asset, filename in ASSETS.items():
        raw_map[asset] = load_asset(os.path.join(BASE_DIR, filename))
        ds = build_asset_dataset(asset, filename)
        parts.append(ds)
        print(f"[{asset}] events={len(ds):,}")

    df = pd.concat(parts, ignore_index=True)
    df = add_splits(df)

    candidate_features = TF_15M + TF_1H + TF_4H
    modes = ["cont_up", "cont_down", "fade_up", "fade_down"]
    holds = [4, 8, 12, 16, 24, 32]
    thresholds = {
        "cont": [0.52, 0.55, 0.58, 0.60, 0.62, 0.65],
        "fade": [0.48, 0.45, 0.42, 0.40, 0.38, 0.35],
    }

    rows = []
    report_lines = [
        "# Specialized Formula Search",
        "",
        "Generated: 2026-03-16",
        "",
        "This report trains separate formulas for each trade family and direction.",
        "",
    ]

    for mode in modes:
        direction = side_direction(mode)
        train_sub = df[(df["split"] == "train") & (df["direction"] == direction)].copy()
        features = stable_feature_selection(train_sub, candidate_features, threshold=0.03)
        if not features:
            features = ["f15_bar_return_atr", "f15_vol_ratio", "f1h_pivot_proximity", "f1h_poc_proximity", "f4h_trend_align"]

        X = train_sub[features].to_numpy(dtype=float)
        y = side_target(mode, train_sub).to_numpy(dtype=float)
        Xz, mean, std = standardize_fit(X)
        w, b = fit_logistic(Xz, y)

        scored = df[df["direction"] == direction].copy()
        scored = apply_formula(scored, features, mean, std, w, b)

        best_row = None
        best_score = -1e18
        for thr in thresholds["cont" if mode.startswith("cont") else "fade"]:
            for hold in holds:
                val_m = aggregate_split(raw_map, scored, "val", mode, thr, hold)
                test_m = aggregate_split(raw_map, scored, "test", mode, thr, hold)
                blind_m = aggregate_split(raw_map, scored, "blind", mode, thr, hold)
                row = {
                    "mode": mode,
                    "threshold": thr,
                    "hold_bars": hold,
                    "features": ",".join(features),
                    "val_score": candidate_score(val_m),
                    "val_ann_return": val_m["ann_return"],
                    "val_avg_trade": val_m["avg_trade"],
                    "val_win_rate": val_m["win_rate"],
                    "val_min_asset_ann": val_m["min_asset_ann_return"],
                    "test_ann_return": test_m["ann_return"],
                    "test_avg_trade": test_m["avg_trade"],
                    "test_win_rate": test_m["win_rate"],
                    "test_min_asset_ann": test_m["min_asset_ann_return"],
                    "blind_ann_return": blind_m["ann_return"],
                    "blind_avg_trade": blind_m["avg_trade"],
                    "blind_win_rate": blind_m["win_rate"],
                    "blind_min_asset_ann": blind_m["min_asset_ann_return"],
                }
                rows.append(row)
                if row["val_score"] > best_score:
                    best_score = row["val_score"]
                    best_row = row

        report_lines.extend([
            f"## {mode}",
            "",
            f"- features: {', '.join(features)}",
            f"- best validation candidate: thr {best_row['threshold']:.3f}, hold {int(best_row['hold_bars'])}",
            f"- val ann {best_row['val_ann_return']:.1%}, test ann {best_row['test_ann_return']:.1%}, blind ann {best_row['blind_ann_return']:.1%}",
            "",
        ])

    results = pd.DataFrame(rows).sort_values(["mode", "val_score"], ascending=[True, False]).reset_index(drop=True)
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

    report_lines.extend(["## Survivors", ""])
    if len(survivors) == 0:
        report_lines.append("- No specialized formula passed the practical filters.")
    else:
        for row in survivors.head(10).itertuples():
            report_lines.append(
                f"- {row.mode} thr {row.threshold:.3f} hold {int(row.hold_bars)} | "
                f"val {row.val_ann_return:.1%} | test {row.test_ann_return:.1%} | blind {row.blind_ann_return:.1%}"
            )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"[REPORT] {REPORT_PATH}")
    print(f"[CSV]    {RESULTS_CSV}")
    print(f"[SURVIVORS] {len(survivors)}")


if __name__ == "__main__":
    main()
