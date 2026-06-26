from __future__ import annotations

from pathlib import Path

import pandas as pd

from flight_delay_prediction.config import MODEL_FEATURES, REQUIRED_COLUMNS, TARGET_COLUMN


def load_raw_data(path: str | Path, sample_size: int | None = None) -> pd.DataFrame:
    """Load the raw CSV. sample_size uses the first N rows for fast weekend iteration."""
    read_kwargs = {"low_memory": False}
    if sample_size:
        read_kwargs["nrows"] = sample_size
    return pd.read_csv(path, **read_kwargs)


def clean_flight_data(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    clean = df.copy()
    clean = clean.drop_duplicates()

    for column in ["cancelled", "diverted"]:
        clean[column] = pd.to_numeric(clean[column], errors="coerce").fillna(0)
    clean = clean[(clean["cancelled"] == 0) & (clean["diverted"] == 0)]

    numeric_columns = [
        "month",
        "day_of_month",
        "day_of_week",
        "crs_dep_time",
        "crs_arr_time",
        "crs_elapsed_time",
        "distance",
        "arr_delay",
    ]
    for column in numeric_columns:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")

    clean = clean.dropna(subset=["arr_delay", "crs_dep_time", "crs_arr_time"])
    clean = clean[clean["crs_dep_time"].between(0, 2359)]
    clean = clean[clean["crs_arr_time"].between(0, 2359)]
    clean = clean[clean["distance"].fillna(0) > 0]

    for column in ["op_unique_carrier", "origin", "dest"]:
        clean[column] = clean[column].astype("string").str.strip().str.upper()
        clean = clean[clean[column].notna() & (clean[column] != "")]

    clean[TARGET_COLUMN] = (clean["arr_delay"] > 15).astype(int)
    return clean[MODEL_FEATURES + [TARGET_COLUMN]].reset_index(drop=True)


def save_clean_data(df: pd.DataFrame, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

