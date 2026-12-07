import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from salary_prediction.job.staging import verify_candidate, set_staging_alias


class FakeClient:
    def __init__(self, report):
        self.report = report
        self.candidate = NS(version="3", status="READY",
                            model_id=report["winning_model_uri"].removeprefix("models:/"),
                            source=report["winning_model_uri"],
                            run_id=report["winning_run_id"])
        self.staging = None

    def get_model_version_by_alias(self, name, alias):
        return self.candidate if alias == "candidate" else self.staging

    def get_logged_model(self, model_id):
        return NS(model_id=model_id, source_run_id=self.report["winning_run_id"])

    def get_run(self, run_id):
        r, m = self.report, self.report["metadata"]
        name, phase, metrics = r["winner"], "final_test", {}
        for candidate, item in r["candidate_results"].items():
            if item["validation_run_id"] == run_id:
                name, phase, metrics = candidate, "validation", item["validation"]
        return NS(info=NS(status="FINISHED"), data=NS(
            tags={"phase": phase, "model": name, "dataset": m["dataset_name"],
                  "code_commit": m["git_commit"]},
            params={"raw_sha256": m["dataset_sha256"], "seed": str(m["seed"]),
                    "train_size": str(m["train_size"]), "test_size": str(m["test_size"]),
                    "validation_size": str(m["validation_size"]), "classifier__n_estimators": "100"},
            metrics=metrics))

    def set_registered_model_alias(self, name, alias, version):
        self.staging = NS(version=version)


@pytest.fixture
def setup():
    root = Path(__file__).resolve().parents[2]
    report = json.loads((root / "docs/lab2_results.json").read_text(encoding="utf-8"))
    policy = json.loads((root / "confs/quality_gate.json").read_text(encoding="utf-8"))
    return FakeClient(report), report, policy


def test_verified_candidate_can_stage(setup):
    client, report, policy = setup
    verified = verify_candidate(client, report, policy)
    assert client.staging is None
    set_staging_alias(client, verified)
    assert client.staging.version == "3"


def test_wrong_artifact_blocks_staging(setup):
    client, report, policy = setup
    client.candidate.model_id = "m-other"
    with pytest.raises(ValueError, match="artifact"):
        verify_candidate(client, report, policy)


def test_failed_gate_blocks_staging(setup):
    client, report, policy = setup
    policy["minimum_validation_metrics"]["f1"] = 0.99
    with pytest.raises(ValueError, match="quality gate"):
        verify_candidate(client, report, policy)


def test_alias_change_blocks_staging(setup):
    client, report, policy = setup
    verified = verify_candidate(client, report, policy)
    client.candidate.version = "4"
    with pytest.raises(ValueError, match="changed"):
        set_staging_alias(client, verified)
    assert client.staging is None


def test_missing_model_id_with_exact_source_can_stage(setup):
    client, report, policy = setup
    client.candidate.model_id = None
    verified = verify_candidate(client, report, policy)
    set_staging_alias(client, verified)
    assert client.staging.version == "3"


def test_missing_model_id_with_wrong_source_blocks(setup):
    client, report, policy = setup
    client.candidate.model_id = None
    client.candidate.source = "models:/m-other"
    with pytest.raises(ValueError, match="artifact"):
        verify_candidate(client, report, policy)


def test_source_changed_after_verification_blocks(setup):
    client, report, policy = setup
    verified = verify_candidate(client, report, policy)
    client.candidate.source = "models:/m-other"
    with pytest.raises(ValueError, match="changed"):
        set_staging_alias(client, verified)
    assert client.staging is None


def test_wrong_run_blocks_staging(setup):
    client, report, policy = setup
    client.candidate.run_id = "wrong-run"
    with pytest.raises(ValueError, match="lineage"):
        verify_candidate(client, report, policy)
