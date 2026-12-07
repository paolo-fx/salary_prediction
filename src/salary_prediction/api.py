"""Local demonstration API; requires outputs/winner_pipeline.joblib from training."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from salary_prediction.commons.utils import project_root
from salary_prediction.job.inference import predict_records

app = FastAPI(title="Adult Income Classifier", version="0.1.0")

class PredictionRequest(BaseModel):
    records: list[dict] = Field(min_length=1)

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

@app.post("/predict")
def predict(payload: PredictionRequest):
    try:
        pipeline = _model()
        report_path = project_root() / "outputs" / "lab2_results.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        return {"predictions": predict_records(pipeline, payload.records,
                    model_version=str(report.get("registered_model", {}).get("version", "local")))}
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
