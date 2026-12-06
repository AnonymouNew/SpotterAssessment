"""Data cleaning and feature engineering for freight rate prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


EQUIPMENT_MAP = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
EARTH_RADIUS_MILES = 3958.8


@dataclass
class FeatureMetadata:
    """Reference statistics learned strictly from training data (plus known city coords)."""

    weight_median: float
    global_mi_median: float
    city_coords: dict[str, tuple[float, float]]
    daily_market_index: dict[str, float]


def extract_city_coords(frames: list[pd.DataFrame]) -> dict[str, tuple[float, float]]:
    """Build city -> (lat, lon) lookup from dataframes that include coordinate columns."""
    coords: dict[str, tuple[float, float]] = {}
    for df in frames:
        for side in ("pickup", "delivery"):
            lat_col, lon_col = f"{side}_lat", f"{side}_lon"
            if side in df.columns and lat_col in df.columns and lon_col in df.columns:
                sub = df[[side, lat_col, lon_col]].dropna().drop_duplicates(subset=[side])
                for row in sub.itertuples(index=False):
                    coords[str(row[0])] = (float(row[1]), float(row[2]))
    return coords


def build_feature_metadata(
    train_df: pd.DataFrame,
    inference_frames: list[pd.DataFrame] | None = None,
) -> FeatureMetadata:
    """Compute imputation statistics from train_df and daily market_index lookup across known dates."""
    abs_w = train_df["weight"].abs().dropna()
    weight_median = float(abs_w.median())
    global_mi_median = float(train_df["market_index"].dropna().median())

    all_frames = [train_df] + (inference_frames or [])
    city_coords = extract_city_coords(all_frames)

    daily_mi: dict[str, float] = {}
    for df in all_frames:
        if "date" in df.columns and "market_index" in df.columns:
            grouped = df.groupby("date")["market_index"].mean().dropna()
            for dt_str, val in grouped.items():
                daily_mi[str(dt_str)] = float(val)

    return FeatureMetadata(
        weight_median=weight_median,
        global_mi_median=global_mi_median,
        city_coords=city_coords,
        daily_market_index=daily_mi,
    )


def _haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> np.ndarray:
    p1 = np.radians(lat1.to_numpy(dtype=float))
    p2 = np.radians(lat2.to_numpy(dtype=float))
    dp = np.radians((lat2 - lat1).to_numpy(dtype=float))
    dl = np.radians((lon2 - lon1).to_numpy(dtype=float))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def engineer_features(df: pd.DataFrame, meta: FeatureMetadata) -> pd.DataFrame:
    """Clean anomalies and construct spatial, load, market, and temporal features.

    Key data quality repairs:
    - Repairs sign-flipped negative weights via abs(weight), then imputes missing values.
    - Excludes `quote_signal` completely due to regime instability/inversion/noise drift.
    - Imputes missing `market_index` (and December chart inputs) from same-day peer mean,
      separating daily market regime (`mi_daily`) from load-level deviation (`mi_dev`).
    - Populates missing lat/lon for fixed-route inputs via known city coordinates.
    """
    d = df.copy()
    d["date_dt"] = pd.to_datetime(d["date"])

    # Fill coordinates if absent (e.g., december_chart_inputs.csv)
    for side in ("pickup", "delivery"):
        lat_col, lon_col = f"{side}_lat", f"{side}_lon"
        if lat_col not in d.columns:
            d[lat_col] = d[side].map(lambda c: meta.city_coords[c][0])
        if lon_col not in d.columns:
            d[lon_col] = d[side].map(lambda c: meta.city_coords[c][1])

    # Repair sign-flipped weights and impute missing values
    d["abs_weight"] = d["weight"].abs().fillna(meta.weight_median)
    d["weight_10k"] = d["abs_weight"] / 10_000.0

    # Daily and load-level market_index handling
    date_keys = d["date"].astype(str)
    mapped_daily = date_keys.map(meta.daily_market_index)
    if "market_index" in d.columns:
        in_frame_daily = d.groupby("date")["market_index"].transform("mean")
        d["mi_daily"] = in_frame_daily.fillna(mapped_daily).fillna(meta.global_mi_median)
        d["mi_clean"] = d["market_index"].fillna(d["mi_daily"])
    else:
        d["mi_daily"] = mapped_daily.fillna(meta.global_mi_median)
        d["mi_clean"] = d["mi_daily"]
    d["mi_dev"] = d["mi_clean"] - d["mi_daily"]

    # Spatial features (coordinate-based so unseen cities generalize smoothly)
    d["dlat"] = d["delivery_lat"] - d["pickup_lat"]
    d["dlon"] = d["delivery_lon"] - d["pickup_lon"]
    d["abs_dlat"] = d["dlat"].abs()
    d["abs_dlon"] = d["dlon"].abs()
    d["mid_lat"] = 0.5 * (d["pickup_lat"] + d["delivery_lat"])
    d["mid_lon"] = 0.5 * (d["pickup_lon"] + d["delivery_lon"])
    d["haversine"] = _haversine_miles(
        d["pickup_lat"], d["pickup_lon"], d["delivery_lat"], d["delivery_lon"]
    )
    d["dist_minus_hav"] = d["distance"] - d["haversine"]

    # Distance & equipment transforms and parametric interactions
    d["log_dist"] = np.log(d["distance"])
    d["inv_dist"] = 1.0 / d["distance"]
    d["sqrt_dist"] = np.sqrt(d["distance"])
    d["eq_code"] = d["equipment"].map(EQUIPMENT_MAP).astype(int)
    d["is_flatbed"] = (d["equipment"] == "Flatbed").astype(float)
    d["is_reefer"] = (d["equipment"] == "Reefer").astype(float)

    d["flat_x_inv_dist"] = d["is_flatbed"] * d["inv_dist"]
    d["reef_x_inv_dist"] = d["is_reefer"] * d["inv_dist"]
    d["flat_x_log_dist"] = d["is_flatbed"] * d["log_dist"]
    d["reef_x_log_dist"] = d["is_reefer"] * d["log_dist"]
    d["flat_x_mi"] = d["is_flatbed"] * d["mi_daily"]
    d["reef_x_mi"] = d["is_reefer"] * d["mi_daily"]
    d["flat_x_w"] = d["is_flatbed"] * d["weight_10k"]
    d["reef_x_w"] = d["is_reefer"] * d["weight_10k"]

    # Temporal features: secular trend (doy), annual seasonality, day-of-week, quarter-end ramp
    d["doy"] = d["date_dt"].dt.dayofyear.astype(float)
    d["dow"] = d["date_dt"].dt.dayofweek.astype(int)
    d["dom"] = d["date_dt"].dt.day.astype(float)
    d["month"] = d["date_dt"].dt.month.astype(int)
    dim = d["date_dt"].dt.days_in_month.astype(float)
    d["is_qe_month"] = (d["month"] % 3 == 0).astype(float)
    d["qe_ramp"] = np.where(d["is_qe_month"] == 1.0, d["dom"] / dim, 0.0)
    d["sin_doy_1"] = np.sin(2.0 * np.pi * d["doy"] / 365.0)
    d["cos_doy_1"] = np.cos(2.0 * np.pi * d["doy"] / 365.0)
    d["sin_dow"] = np.sin(2.0 * np.pi * d["dow"] / 7.0)
    d["cos_dow"] = np.cos(2.0 * np.pi * d["dow"] / 7.0)

    return d
