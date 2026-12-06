"""End-to-end training, validation, diagnostic plotting, and inference pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import build_feature_metadata, engineer_features
from .model import FreightRateHybridModel, detect_rate_outliers
from .validation import run_validation_suite


def save_eda_diagnostic_plot(train_raw: pd.DataFrame, val_raw: pd.DataFrame, output_path: Path) -> None:
    """Plot quote_signal monthly correlation drift and clean temporal rate-per-mile behavior."""
    tr = train_raw.copy()
    tr["date_dt"] = pd.to_datetime(tr["date"])
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    tr["ym"] = tr["date_dt"].dt.to_period("M").astype(str)

    # Monthly correlation of quote_signal vs distance (also computable on unlabeled validation!)
    tr_corr = tr.groupby("ym").apply(lambda g: g["quote_signal"].corr(g["distance"]), include_groups=False)
    va = val_raw.copy()
    va["ym"] = pd.to_datetime(va["date"]).dt.to_period("M").astype(str)
    va_corr = va.groupby("ym").apply(lambda g: g["quote_signal"].corr(g["distance"]), include_groups=False)
    all_corr = pd.concat([tr_corr, va_corr])

    # Monthly correlation of quote_signal vs clean rpm in train
    clean = tr[(tr["rpm"] > 1.40) & (tr["rpm"] < 3.65)]
    rpm_corr = clean.groupby("ym").apply(lambda g: g["quote_signal"].corr(g["rpm"]), include_groups=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), dpi=180)

    months = list(all_corr.index)
    x = np.arange(len(months))
    colors = ["#064A56" if i < len(tr_corr) else "#D97724" for i in range(len(months))]
    ax1.bar(x, all_corr.values, color=colors, alpha=0.85, label="corr(quote_signal, distance)")
    ax1.plot(np.arange(len(rpm_corr)), rpm_corr.values, color="#C43B3B", marker="o", linewidth=2.0, label="corr(quote_signal, rpm) [train]")
    ax1.axhline(0.0, color="#455A60", linewidth=0.9, linestyle="--")
    ax1.set_title("quote_signal Regime Instability (Train vs Validation)", loc="left", fontsize=10.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[5:] for m in months])
    ax1.set_xlabel("2025 Month (11-12 = Validation)")
    ax1.set_ylabel("Pearson Correlation")
    ax1.set_ylim(-1.1, 1.1)
    ax1.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right")

    # Right panel: outlier separation in train_test rpm
    inliers = clean["rpm"]
    outliers = tr.drop(clean.index)["rpm"]
    ax2.hist(inliers, bins=55, color="#064A56", alpha=0.85, label=f"Clean loads (n={len(inliers):,})")
    ax2.hist(np.clip(outliers, 0, 8.0), bins=40, color="#C43B3B", alpha=0.75, label=f"Target outliers (n={len(outliers):,}, clipped at 8)")
    ax2.set_title("Target Outlier Separation (Rate per Mile)", loc="left", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Posted Rate / Distance ($/mi)")
    ax2.set_ylabel("Load Count")
    ax2.set_yscale("log")
    ax2.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    results_dir = root / "scorer_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(data_dir / "train_test.csv")
    val_raw = pd.read_csv(data_dir / "validation.csv")
    template = pd.read_csv(data_dir / "validation_predictions_template.csv")
    dec_inputs = pd.read_csv(data_dir / "december_chart_inputs.csv")

    # 1. Data quality diagnostics & robust outlier filtering
    base_meta = build_feature_metadata(train_raw)
    base_feat = engineer_features(train_raw, base_meta)
    raw_rpm = train_raw["posted_rate"] / train_raw["distance"]
    inlier_mask = detect_rate_outliers(base_feat, raw_rpm, log_ratio_threshold=0.35)
    clean_train = train_raw.loc[inlier_mask].copy()

    n_total = len(train_raw)
    n_outliers = int((~inlier_mask).sum())
    print(f"Loaded train_test: {n_total:,} rows | Inliers kept: {len(clean_train):,} | Outliers removed: {n_outliers:,} ({100*n_outliers/n_total:.2f}%)")
    print(f"Negative weights repaired: train={(train_raw['weight'] < 0).sum()}, val={(val_raw['weight'] < 0).sum()}")
    print(f"Missing weights imputed: train={train_raw['weight'].isna().sum()}, val={val_raw['weight'].isna().sum()}")
    print(f"Missing market_index imputed: train={train_raw['market_index'].isna().sum()}, val={val_raw['market_index'].isna().sum()}")

    # 2. Save EDA diagnostic chart
    save_eda_diagnostic_plot(train_raw, val_raw, results_dir / "eda_diagnostics.png")

    # 3. Run temporal & spatio-temporal validation suite on clean_train
    val_summary = run_validation_suite(clean_train, results_dir)
    val_summary["data_quality"] = {
        "train_total_rows": n_total,
        "train_inlier_rows": len(clean_train),
        "train_outlier_rows_removed": n_outliers,
        "train_negative_weights_repaired": int((train_raw["weight"] < 0).sum()),
        "val_negative_weights_repaired": int((val_raw["weight"] < 0).sum()),
        "train_missing_weights": int(train_raw["weight"].isna().sum()),
        "val_missing_weights": int(val_raw["weight"].isna().sum()),
        "train_missing_market_index": int(train_raw["market_index"].isna().sum()),
        "val_missing_market_index": int(val_raw["market_index"].isna().sum()),
        "unseen_cities_in_val": sorted(set(val_raw["pickup"].unique()) - set(train_raw["pickup"].unique())),
    }

    print("\n=== Validation Summary ===")
    for row in val_summary["expanding_temporal_cv"]:
        hb = row["hybrid"]
        bs = row["baseline_tree"]
        print(
            f"  {row['fold']}: Hybrid MAE=${hb['mae']:.2f}, RMSE=${hb['rmse']:.2f}, MAPE={hb['mape']:.2f}%, Bias=${hb['bias']:+.2f} "
            f"(vs Tree-only MAE=${bs['mae']:.2f}, Bias=${bs['bias']:+.2f})"
        )
    hm2 = val_summary["two_month_holdout"]["hybrid"]
    print(f"  2-Month Holdout (Sep-Oct): MAE=${hm2['mae']:.2f}, RMSE=${hm2['rmse']:.2f}, MAPE={hm2['mape']:.2f}%, R2={hm2['r2']:.5f}")
    sp = val_summary["spatio_temporal_holdout"]
    print(
        f"  Spatio-Temporal Holdout (8 unseen cities): Seen MAPE={sp['seen_metrics']['mape']:.2f}% (MAE=${sp['seen_metrics']['mae']:.2f}) | "
        f"Unseen MAPE={sp['unseen_metrics']['mape']:.2f}% (MAE=${sp['unseen_metrics']['mae']:.2f})"
    )

    with open(results_dir / "validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2)

    # 4. Train final model on all cleaned Jan-Oct development rows
    full_meta = build_feature_metadata(clean_train, inference_frames=[val_raw])
    full_train_feat = engineer_features(clean_train, full_meta)
    full_train_rpm = clean_train["posted_rate"] / clean_train["distance"]

    final_model = FreightRateHybridModel()
    final_model.fit(full_train_feat, full_train_rpm)

    # 5. Predict validation.csv and align strictly with validation_predictions_template.csv
    val_feat = engineer_features(val_raw, full_meta)
    val_preds = pd.DataFrame(
        {
            "load_id": val_raw["load_id"].astype(str),
            "predicted_rate": np.round(final_model.predict_rate(val_feat), 2),
        }
    )
    merged_preds = template[["load_id"]].merge(val_preds, on="load_id", how="left")
    if merged_preds["predicted_rate"].isna().any():
        raise RuntimeError("Missing predicted_rate values after aligning with template!")
    out_val_path = root / "validation_predictions.csv"
    merged_preds.to_csv(out_val_path, index=False)
    print(f"\nSaved {out_val_path} ({len(merged_preds):,} rows)")

    # 6. Predict december_chart_inputs.csv
    dec_feat = engineer_features(dec_inputs, full_meta)
    dec_out = dec_inputs.copy()
    dec_out["predicted_rate"] = np.round(final_model.predict_rate(dec_feat), 2)
    dec_path = data_dir / "december_chart_inputs.csv"
    dec_out.to_csv(dec_path, index=False)
    print(f"Updated {dec_path} ({len(dec_out)} rows)")

    # 7. Run Spotter's official score.py validation & chart generator
    subprocess.run(
        [
            sys.executable,
            str(root / "score.py"),
            "--predictions",
            str(out_val_path),
            "--december-predictions",
            str(dec_path),
            "--output-dir",
            str(results_dir),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
