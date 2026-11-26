from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ids_unsw.api import create_app

CATEGORIES = {"Normal", "Generic", "Exploits"}


@pytest.fixture
def client(model_path: Path) -> TestClient:
    with TestClient(create_app(model_path)) as test_client:
        yield test_client


def test_predict_returns_expected_shape(client: TestClient, valid_record: dict) -> None:
    response = client.post("/predict", json=valid_record)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"attack", "attack_category", "probability_attack"}
    assert isinstance(body["attack"], bool)
    assert body["attack_category"] in CATEGORIES
    assert 0.0 <= body["probability_attack"] <= 1.0
    assert body["attack"] == (body["probability_attack"] >= 0.5)


def test_predict_rejects_malformed_record(client: TestClient, valid_record: dict) -> None:
    missing_field = {k: v for k, v in valid_record.items() if k != "dur"}
    wrong_type = {**valid_record, "spkts": "many"}

    assert client.post("/predict", json=missing_field).status_code == 422
    assert client.post("/predict", json=wrong_type).status_code == 422


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_app_fails_clearly_when_model_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="ids_unsw.train"):
        create_app(tmp_path / "missing.joblib")
