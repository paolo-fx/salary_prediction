"""Offline HTTP integration with a real fitted sklearn pipeline."""
import pandas as pd
from fastapi.testclient import TestClient

from salary_prediction import api
from salary_prediction.commons.constants import CATEGORICAL, NUMERIC
from salary_prediction.job.training import make_pipeline
from salary_prediction.service import app


def test_prediction_http_and_metrics(monkeypatch, tmp_path):
    records = [{**{c: "private" for c in CATEGORICAL},
                **{c: 20 + i for c in NUMERIC}} for i in range(20)]
    model = make_pipeline("logistic_regression")
    model.fit(pd.DataFrame(records), [">50k" if i >= 10 else "<=50k" for i in range(20)])
    monkeypatch.setattr(api, "_model", lambda: model)
    monkeypatch.setattr(api, "project_root", lambda: tmp_path)
    with TestClient(app) as client:
        before = client.get("/metrics").json()
        response = client.post("/predict", json={"records": records[:1]})
        assert response.status_code == 200
        prediction = response.json()["predictions"][0]
        assert prediction["label"] in ("<=50k", ">50k")
        assert 0 <= prediction["probability_above_50k"] <= 1
        assert client.post("/predict", json={"records": [{"age": 20}]}).status_code == 422
        after = client.get("/metrics").json()
        assert after["requests"] == before["requests"] + 2
        assert after["client_errors"] == before["client_errors"] + 1


def test_untrained_service_returns_503(monkeypatch):
    def no_model():
        raise FileNotFoundError("missing model")
    monkeypatch.setattr(api, "_model", no_model)
    with TestClient(app) as client:
        assert client.post("/predict", json={"records": [{"age": 30}]}).status_code == 503
