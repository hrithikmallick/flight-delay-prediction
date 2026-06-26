from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def hhmm_to_minutes(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    hhmm = int(float(value))
    hours = hhmm // 100
    minutes = hhmm % 100
    if hours > 23 or minutes > 59:
        return float("nan")
    return float(hours * 60 + minutes)


class FlightFeatureBuilder(BaseEstimator, TransformerMixin):
    """Create scheduled-time and route features before column preprocessing."""

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> "FlightFeatureBuilder":
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        df = x.copy()
        df["crs_dep_minutes"] = df["crs_dep_time"].map(hhmm_to_minutes)
        df["crs_arr_minutes"] = df["crs_arr_time"].map(hhmm_to_minutes)
        df["dep_hour"] = (df["crs_dep_minutes"] // 60).astype("float")
        df["arr_hour"] = (df["crs_arr_minutes"] // 60).astype("float")
        df["is_weekend"] = df["day_of_week"].isin([6, 7]).astype(int)
        df["route"] = df["origin"].astype(str) + "_" + df["dest"].astype(str)
        return df.drop(columns=["crs_dep_time", "crs_arr_time"], errors="ignore")


CATEGORICAL_FEATURES = ["op_unique_carrier", "origin", "dest", "route"]
NUMERIC_FEATURES = [
    "month",
    "day_of_month",
    "day_of_week",
    "crs_elapsed_time",
    "distance",
    "crs_dep_minutes",
    "crs_arr_minutes",
    "dep_hour",
    "arr_hour",
    "is_weekend",
]

