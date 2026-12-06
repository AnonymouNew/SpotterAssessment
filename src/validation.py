"""Temporal and spatio-temporal validation suite for freight rate modeling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import build_feature_metadata, engineer_features
from .model import RESIDUAL_TREE_COLS, FreightRateHybridModel


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics on total posted_rate ($)."""
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / y_true) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    bias = float(np.mean(err))
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2, "bias": bias}


def _fit_eval_split(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, float]]:
    """Fit both naive tree baseline (without trend extrapolation) and hybrid model on a split."""
    meta = build_feature_metadata(train_raw)
    tr_feat = engineer_features(train_raw, meta)
    te_feat = engineer_features(test_raw, meta)
    tr_rpm = train_raw["posted_rate"] / train_raw["distance"]
    y_test = test_raw["posted_rate"].to_numpy(dtype=float)

    # Baseline tree model (cannot extrapolate secular doy trend)
    baseline = HistGradientBoostingRegressor(
        max_iter=350, max_leaf_nodes=45, learning_rate=0.04, min_samples_leaf=40, random_state=42
    )
    baseline.fit(tr_feat[RESIDUAL_TREE_COLS], tr_rpm)
    p_base = baseline.predict(te_feat[RESIDUAL_TREE_COLS]) * te_feat["distance"].to_numpy(dtype=float)

    # Hybrid Spline-Ridge + Residual HGBR
    hybrid = FreightRateHybridModel()
    hybrid.fit(tr_feat, tr_rpm)
    p_hyb = hybrid.predict_rate(te_feat)

    return compute_metrics(y_test, p_base), compute_metrics(y_test, p_hyb)


def run_validation_suite(
    clean_train_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    """Run expanding temporal CV, 2-month holdout, and spatio-temporal unseen-city holdout."""
    df = clean_train_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])

    # 1. Expanding window monthly folds (Jul, Aug, Sep, Oct)
    expanding_folds = [
        ("2025-07-01", "2025-08-01", "Jul 2025"),
        ("2025-08-01", "2025-09-01", "Aug 2025"),
        ("2025-09-01", "2025-10-01", "Sep 2025"),
        ("2025-10-01", "2025-11-01", "Oct 2025"),
    ]
    expanding_results = []
    for start, end, label in expanding_folds:
        tr = df[df["date_dt"] < start]
        te = df[(df["date_dt"] >= start) & (df["date_dt"] < end)]
        m_base, m_hyb = _fit_eval_split(tr, te)
        expanding_results.append(
            {
                "fold": label,
                "train_n": len(tr),
                "test_n": len(te),
                "baseline_tree": m_base,
                "hybrid": m_hyb,
            }
        )

    # 2. 2-Month forward holdout (Jan-Aug -> Sep-Oct, matching Nov-Dec forecast horizon)
    tr_2m = df[df["date_dt"] < "2025-09-01"]
    te_2m = df[df["date_dt"] >= "2025-09-01"]
    m_2m_base, m_2m_hyb = _fit_eval_split(tr_2m, te_2m)

    # 3. Spatio-temporal unseen-city holdout (hold out 8 cities in Sep-Oct)
    rng = np.random.RandomState(42)
    all_cities = sorted(df["pickup"].unique())
    held_cities = set(rng.choice(all_cities, size=8, replace=False))
    tr_sp = tr_2m[~tr_2m["pickup"].isin(held_cities) & ~tr_2m["delivery"].isin(held_cities)]
    te_seen = te_2m[~te_2m["pickup"].isin(held_cities) & ~te_2m["delivery"].isin(held_cities)]
    te_unseen = te_2m[te_2m["pickup"].isin(held_cities) | te_2m["delivery"].isin(held_cities)]

    meta_sp = build_feature_metadata(tr_sp)
    hyb_sp = FreightRateHybridModel().fit(
        engineer_features(tr_sp, meta_sp), tr_sp["posted_rate"] / tr_sp["distance"]
    )
    p_seen = hyb_sp.predict_rate(engineer_features(te_seen, meta_sp))
    p_unseen = hyb_sp.predict_rate(engineer_features(te_unseen, meta_sp))

    results = {
        "expanding_temporal_cv": expanding_results,
        "two_month_holdout": {
            "train_n": len(tr_2m),
            "test_n": len(te_2m),
            "baseline_tree": m_2m_base,
            "hybrid": m_2m_hyb,
        },
        "spatio_temporal_holdout": {
            "held_out_cities": sorted(held_cities),
            "seen_n": len(te_seen),
            "seen_metrics": compute_metrics(te_seen["posted_rate"].to_numpy(dtype=float), p_seen),
            "unseen_n": len(te_unseen),
            "unseen_metrics": compute_metrics(te_unseen["posted_rate"].to_numpy(dtype=float), p_unseen),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _save_validation_plot(expanding_results, output_dir / "temporal_validation.png")
    return results


def _save_validation_plot(expanding_results: list[dict[str, Any]], output_path: Path) -> None:
    """Create a comparison chart of Baseline Tree vs Hybrid Model across expanding folds."""
    labels = [r["fold"] for r in expanding_results]
    base_mae = [r["baseline_tree"]["mae"] for r in expanding_results]
    hyb_mae = [r["hybrid"]["mae"] for r in expanding_results]
    base_bias = [r["baseline_tree"]["bias"] for r in expanding_results]
    hyb_bias = [r["hybrid"]["bias"] for r in expanding_results]

    x = np.arange(len(labels))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=180)
    ax1.bar(x - width / 2, base_mae, width, label="Tree Only (No Trend Extrap.)", color="#9DAFB3")
    ax1.bar(x + width / 2, hyb_mae, width, label="Hybrid Spline-Ridge + HGBR", color="#064A56")
    ax1.set_title("Expanding Temporal Holdout MAE ($)", loc="left", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("MAE ($)")
    ax1.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.5)

    ax2.bar(x - width / 2, base_bias, width, label="Tree Only Bias", color="#C46D5E")
    ax2.bar(x + width / 2, hyb_bias, width, label="Hybrid Bias", color="#064A56")
    ax2.axhline(0, color="#455A60", linewidth=0.9, linestyle="--")
    ax2.set_title("Mean Prediction Bias ($)", loc="left", fontsize=11, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Mean (Predicted - Actual) ($)")
    ax2.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
