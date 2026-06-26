from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from flight_delay_prediction.config import (
    DATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    MODEL_FEATURES,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from flight_delay_prediction.data import clean_flight_data, load_raw_data, save_clean_data
from flight_delay_prediction.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    FlightFeatureBuilder,
)


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
        ]
    )

    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_pipeline(estimator, scale_numeric: bool = False) -> Pipeline:
    return Pipeline(
        [
            ("features", FlightFeatureBuilder()),
            ("preprocess", build_preprocessor(scale_numeric=scale_numeric)),
            ("model", estimator),
        ]
    )


def evaluate_model(name: str, model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(x_test)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x_test)[:, 1]
    else:
        probabilities = predictions

    return {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }


def save_evaluation_plots(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series, reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    predictions = model.predict(x_test)

    cm = confusion_matrix(y_test, predictions)
    ConfusionMatrixDisplay(cm, display_labels=["On time", "Delayed"]).plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(reports_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    RocCurveDisplay.from_estimator(model, x_test, y_test)
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(reports_dir / "roc_curve.png", dpi=160)
    plt.close()


def train(args: argparse.Namespace) -> pd.DataFrame:
    models_dir = Path(args.models_dir)
    reports_dir = Path(args.reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw_data(args.data_path, sample_size=args.sample_size)
    clean = clean_flight_data(raw)
    save_clean_data(clean, args.processed_data_path)

    x = clean[MODEL_FEATURES]
    y = clean[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scale_pos_weight = max((y_train == 0).sum() / max((y_train == 1).sum(), 1), 1)
    candidates: dict[str, Pipeline] = {
        "logistic_regression": build_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced"),
            scale_numeric=True,
        ),
        "random_forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=160,
                max_depth=18,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
        "xgboost": build_pipeline(
            XGBClassifier(
                n_estimators=250,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
    }

    metrics = []
    fitted_models = {}
    for name, pipeline in candidates.items():
        pipeline.fit(x_train, y_train)
        fitted_models[name] = pipeline
        metrics.append(evaluate_model(name, pipeline, x_test, y_test))

    best_name = max(metrics, key=lambda row: row["roc_auc"])["model"]
    best_model = fitted_models[best_name]

    if args.tune_xgboost:
        xgb_pipeline = candidates["xgboost"]
        search = RandomizedSearchCV(
            estimator=xgb_pipeline,
            param_distributions={
                "model__n_estimators": [150, 250, 400],
                "model__max_depth": [3, 5, 7],
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__subsample": [0.75, 0.9, 1.0],
                "model__colsample_bytree": [0.75, 0.9, 1.0],
            },
            n_iter=args.tuning_iter,
            scoring="roc_auc",
            cv=3,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbose=1,
        )
        search.fit(x_train, y_train)
        tuned_model = search.best_estimator_
        tuned_metrics = evaluate_model("xgboost_tuned", tuned_model, x_test, y_test)
        tuned_metrics["best_params"] = search.best_params_
        metrics.append(tuned_metrics)
        if tuned_metrics["roc_auc"] >= max(row["roc_auc"] for row in metrics[:-1]):
            best_name = "xgboost_tuned"
            best_model = tuned_model

    metrics_df = pd.DataFrame(metrics).sort_values("roc_auc", ascending=False)
    metrics_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    (reports_dir / "metrics.json").write_text(
        json.dumps(
            {
                "best_model": best_name,
                "sample_size": args.sample_size,
                "rows_after_cleaning": int(len(clean)),
                "target_rate": float(y.mean()),
                "metrics": metrics_df.to_dict(orient="records"),
            },
            indent=2,
        )
    )

    save_evaluation_plots(best_model, x_test, y_test, reports_dir)
    joblib.dump(best_model, args.model_path)

    print(metrics_df.to_string(index=False))
    print(f"\nSaved best model ({best_name}) to {args.model_path}")
    return metrics_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train flight delay prediction models.")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--processed-data-path", type=Path, default=PROCESSED_DATA_PATH)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--sample-size", type=int, default=200_000, help="Rows to read; use 0 for all rows.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--tune-xgboost", action="store_true")
    parser.add_argument("--tuning-iter", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
