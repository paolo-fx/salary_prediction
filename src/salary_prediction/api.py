"""Local demonstration API; requires outputs/winner_pipeline.joblib from training."""
import json
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import ConfigDict, StringConstraints, field_validator

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from salary_prediction.commons.utils import project_root
from salary_prediction.job.inference import predict_records

app = FastAPI(title="Adult Income Classifier", version="0.1.0")

NonnegativeInt = Annotated[int, Field(ge=0, strict=True)]
Category = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AdultRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: NonnegativeInt
    fnlwgt: NonnegativeInt
    education_num: NonnegativeInt
    capital_gain: NonnegativeInt
    capital_loss: NonnegativeInt
    hours_per_week: NonnegativeInt
    workclass: Category
    education: Category
    marital_status: Category
    occupation: Category
    relationship: Category
    race: Category
    sex: Category
    native_country: Category

    @field_validator("workclass", "education", "marital_status", "occupation",
                     "relationship", "race", "sex", "native_country")
    @classmethod
    def normalize_category(cls, value: str) -> str:
        value = value.lower()
        if value in ("?", "nan"):
            raise ValueError("Missing category")
        return value


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[AdultRecord] = Field(min_length=1)


class Prediction(BaseModel):
    label: Literal["<=50k", ">50k"]
    probability_above_50k: float | None = Field(ge=0, le=1)
    model_version: str


class PredictionResponse(BaseModel):
    predictions: list[Prediction]

@lru_cache(maxsize=1)
def _model():
    path = project_root() / "outputs" / "winner_pipeline.joblib"
    if not path.exists():
        raise FileNotFoundError("Train the model first: uv run python run_lab2.py")
    return joblib.load(path)  # Only load trusted, locally generated artifacts.

@app.get("/health")
def health():
    path = project_root() / "outputs" / "winner_pipeline.joblib"
    return {"status": "ready" if path.exists() else "untrained", "model_file": str(path)}

@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    try:
        pipeline = _model()
        report_path = project_root() / "outputs" / "lab2_results.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        return {"predictions": predict_records(pipeline, [record.model_dump() for record in payload.records],
                    model_version=str(report.get("registered_model", {}).get("version", "local")))}
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
