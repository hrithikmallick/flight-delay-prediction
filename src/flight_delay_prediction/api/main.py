from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from flight_delay_prediction.config import MODEL_PATH

app = FastAPI(
    title="Flight Delay Prediction API",
    description="Predict whether a flight will arrive more than 15 minutes late.",
    version="0.1.0",
)


class FlightRequest(BaseModel):
    month: int = Field(..., ge=1, le=12, examples=[1])
    day_of_month: int = Field(..., ge=1, le=31, examples=[15])
    day_of_week: int = Field(..., ge=1, le=7, examples=[1])
    op_unique_carrier: str = Field(..., min_length=1, max_length=5, examples=["DL"])
    origin: str = Field(..., min_length=3, max_length=3, examples=["JFK"])
    dest: str = Field(..., min_length=3, max_length=3, examples=["LAX"])
    crs_dep_time: int = Field(..., ge=0, le=2359, examples=[1430])
    crs_arr_time: int = Field(..., ge=0, le=2359, examples=[1735])
    crs_elapsed_time: float = Field(..., gt=0, examples=[365])
    distance: float = Field(..., gt=0, examples=[2475])


class PredictionResponse(BaseModel):
    delayed: bool
    prediction: int
    delay_probability: float


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Run training first.")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: FlightRequest) -> PredictionResponse:
    try:
        model = load_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    row = payload.model_dump()
    row["op_unique_carrier"] = row["op_unique_carrier"].upper()
    row["origin"] = row["origin"].upper()
    row["dest"] = row["dest"].upper()
    frame = pd.DataFrame([row])

    prediction = int(model.predict(frame)[0])
    probability = float(model.predict_proba(frame)[0, 1])
    return PredictionResponse(
        delayed=bool(prediction),
        prediction=prediction,
        delay_probability=round(probability, 4),
    )


def run() -> None:
    uvicorn.run("flight_delay_prediction.api.main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    run()

