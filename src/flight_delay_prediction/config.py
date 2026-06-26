from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "dataset" / "flight_data_2024.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "clean_flight_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_PATH = MODELS_DIR / "best_model.joblib"

TARGET_COLUMN = "is_delayed"
RANDOM_STATE = 42

MODEL_FEATURES = [
    "month",
    "day_of_month",
    "day_of_week",
    "op_unique_carrier",
    "origin",
    "dest",
    "crs_dep_time",
    "crs_arr_time",
    "crs_elapsed_time",
    "distance",
]

REQUIRED_COLUMNS = MODEL_FEATURES + ["arr_delay", "cancelled", "diverted"]

