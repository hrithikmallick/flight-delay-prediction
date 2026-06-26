# Flight Delay Prediction

End-to-end machine learning project that predicts whether a flight will arrive more than 15 minutes late. It includes data cleaning, EDA, feature engineering, model training, evaluation reports, a FastAPI prediction API, and Docker packaging.

## Project Structure

```text
.
├── dataset/flight_data_2024.csv
├── data/processed/
├── notebooks/eda.ipynb
├── reports/
├── models/
├── src/flight_delay_prediction/
│   ├── data.py
│   ├── features.py
│   ├── train.py
│   └── api/main.py
├── tests/
├── Dockerfile
└── pyproject.toml
```

## Setup

```powershell
uv sync --extra dev
```

The project uses `uv` to create `.venv` and install all dependencies from `pyproject.toml`.

## Dataset

The dataset is expected at `dataset/flight_data_2024.csv`. The target is created from `arr_delay > 15`, where `1` means delayed and `0` means on time. Training avoids leakage by using scheduled and route-level fields only:

`month`, `day_of_month`, `day_of_week`, `op_unique_carrier`, `origin`, `dest`, `crs_dep_time`, `crs_arr_time`, `crs_elapsed_time`, and `distance`.

## EDA

Open the notebook:

```powershell
uv run jupyter notebook notebooks/eda.ipynb
```

The notebook checks shape, data types, missing values, duplicates, target distribution, carrier delay rates, distance distributions, and scheduled departure-hour patterns.

## Train Models

Fast weekend run on the first 200,000 rows:

```powershell
uv run train-flight-delay
```

Train with XGBoost hyperparameter tuning:

```powershell
uv run train-flight-delay --tune-xgboost --tuning-iter 8
```

Use the full dataset:

```powershell
uv run train-flight-delay --sample-size 0
```

Outputs:

- `data/processed/clean_flight_data.csv`
- `reports/model_comparison.csv`
- `reports/metrics.json`
- `reports/confusion_matrix.png`
- `reports/roc_curve.png`
- `models/best_model.joblib`

## Models

The training script compares:

- Logistic Regression baseline
- Random Forest
- XGBoost
- Optional tuned XGBoost with cross-validation

Metrics recorded: accuracy, precision, recall, F1 score, and ROC-AUC.

## Evaluation Screenshots

Generated evaluation artifacts are written to `reports/` after training.

![Confusion Matrix](reports/confusion_matrix.png)

![ROC Curve](reports/roc_curve.png)

## API

Start the FastAPI app after training:

```powershell
uv run uvicorn flight_delay_prediction.api.main:app --reload
```

Swagger UI is available at `http://127.0.0.1:8000/docs`.

Example request:

```powershell
curl -X POST "http://127.0.0.1:8000/predict" `
  -H "Content-Type: application/json" `
  -d '{"month":1,"day_of_month":15,"day_of_week":1,"op_unique_carrier":"DL","origin":"JFK","dest":"LAX","crs_dep_time":1430,"crs_arr_time":1735,"crs_elapsed_time":365,"distance":2475}'
```

Example response:

```json
{
  "delayed": false,
  "prediction": 0,
  "delay_probability": 0.2184
}
```

## Docker

Build and run after creating `models/best_model.joblib`:

```powershell
docker build -t flight-delay-api .
docker run --rm -p 8000:8000 flight-delay-api
```

Then test `http://127.0.0.1:8000/docs`.

## Architecture

```mermaid
flowchart LR
    A[Raw CSV dataset] --> B[Cleaning]
    B --> C[Feature Engineering]
    C --> D[Train/Test Split]
    D --> E[Model Comparison]
    E --> F[Best Pipeline joblib]
    F --> G[FastAPI /predict]
    G --> H[Docker Container]
```

## Validation

```powershell
uv sync --extra dev
uv run pytest
uv run train-flight-delay --sample-size 50000
uv run uvicorn flight_delay_prediction.api.main:app --reload
docker build -t flight-delay-api .
```

The API returns `503` from `/predict` until `models/best_model.joblib` exists, and `/health` remains available for container checks.
