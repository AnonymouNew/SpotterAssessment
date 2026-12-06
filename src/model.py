"""Hybrid Spline-Ridge + Multi-Seed Residual Gradient Boosting model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler


SPLINE_COLS = [
    "log_dist",
    "abs_weight",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "mi_daily",
    "qe_ramp",
]

LINEAR_COLS = [
    "distance",
    "inv_dist",
    "sqrt_dist",
    "is_flatbed",
    "is_reefer",
    "flat_x_inv_dist",
    "reef_x_inv_dist",
    "flat_x_log_dist",
    "reef_x_log_dist",
    "flat_x_mi",
    "reef_x_mi",
    "flat_x_w",
    "reef_x_w",
    "mi_dev",
    "doy",
    "sin_doy_1",
    "cos_doy_1",
    "sin_dow",
    "cos_dow",
]

RESIDUAL_TREE_COLS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "dlat",
    "dlon",
    "abs_dlat",
    "abs_dlon",
    "mid_lat",
    "mid_lon",
    "haversine",
    "dist_minus_hav",
    "distance",
    "log_dist",
    "inv_dist",
    "sqrt_dist",
    "abs_weight",
    "eq_code",
    "mi_clean",
    "mi_daily",
    "mi_dev",
    "dow",
    "dom",
    "is_qe_month",
    "qe_ramp",
]


def detect_rate_outliers(
    feat_df: pd.DataFrame,
    rpm: pd.Series,
    log_ratio_threshold: float = 0.35,
    random_state: int = 42,
) -> pd.Series:
    """Identify corrupted posted_rate rows using a robust L1-loss baseline fit.

    Returns a boolean Series where True indicates an inlier row.
    """
    robust_cols = RESIDUAL_TREE_COLS + ["doy"]
    robust_model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=200,
        max_leaf_nodes=31,
        learning_rate=0.06,
        min_samples_leaf=40,
        random_state=random_state,
    )
    robust_model.fit(feat_df[robust_cols], rpm)
    pred_rpm = np.clip(robust_model.predict(feat_df[robust_cols]), 0.5, None)
    log_ratio = np.abs(np.log(rpm.to_numpy(dtype=float) / pred_rpm))
    return pd.Series(log_ratio <= log_ratio_threshold, index=feat_df.index)


class FreightRateHybridModel:
    """Two-stage hybrid regressor combining trend-extrapolating Spline-Ridge and HGBR."""

    def __init__(
        self,
        ridge_alpha: float = 5.0,
        seeds: tuple[int, ...] = (42, 100, 2025),
        max_iter: int = 450,
        max_leaf_nodes: int = 45,
        learning_rate: float = 0.04,
        min_samples_leaf: int = 40,
        l2_regularization: float = 2.0,
    ) -> None:
        self.ridge_alpha = ridge_alpha
        self.seeds = seeds
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.learning_rate = learning_rate
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.stage1_: Pipeline | None = None
        self.stage2_models_: list[HistGradientBoostingRegressor] = []

    def fit(self, feat_df: pd.DataFrame, rpm: pd.Series) -> "FreightRateHybridModel":
        """Fit Stage-1 Spline-Ridge on rpm and Stage-2 multi-seed HGBR on residuals."""
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "spline",
                    Pipeline(
                        steps=[
                            (
                                "sp",
                                SplineTransformer(
                                    n_knots=7, degree=3, extrapolation="linear"
                                ),
                            ),
                            ("sc", StandardScaler()),
                        ]
                    ),
                    SPLINE_COLS,
                ),
                ("linear", StandardScaler(), LINEAR_COLS),
                ("dow", OneHotEncoder(drop="first", handle_unknown="ignore"), ["dow"]),
            ]
        )
        self.stage1_ = Pipeline(
            steps=[("pre", preprocessor), ("ridge", Ridge(alpha=self.ridge_alpha))]
        )
        self.stage1_.fit(feat_df, rpm)
        residuals = rpm - self.stage1_.predict(feat_df)

        self.stage2_models_ = []
        X_tree = feat_df[RESIDUAL_TREE_COLS]
        for seed in self.seeds:
            model = HistGradientBoostingRegressor(
                loss="squared_error",
                max_iter=self.max_iter,
                max_leaf_nodes=self.max_leaf_nodes,
                learning_rate=self.learning_rate,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                random_state=seed,
            )
            model.fit(X_tree, residuals)
            self.stage2_models_.append(model)
        return self

    def predict_rpm(self, feat_df: pd.DataFrame) -> np.ndarray:
        """Predict rate per mile ($/mile)."""
        if self.stage1_ is None or not self.stage2_models_:
            raise RuntimeError("Model must be fitted before calling predict_rpm.")
        base = self.stage1_.predict(feat_df)
        X_tree = feat_df[RESIDUAL_TREE_COLS]
        res = np.mean([m.predict(X_tree) for m in self.stage2_models_], axis=0)
        return np.clip(base + res, 0.5, None)

    def predict_rate(self, feat_df: pd.DataFrame) -> np.ndarray:
        """Predict total load posted_rate ($)."""
        rpm = self.predict_rpm(feat_df)
        return rpm * feat_df["distance"].to_numpy(dtype=float)
