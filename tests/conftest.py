from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ids_unsw.api import FlowRecord
from ids_unsw.features import feature_columns
from ids_unsw.train import fit_bundle, save_bundle

CATEGORIES = ["Normal", "Generic", "Exploits"]


def make_flows(n: int = 240, seed: int = 0) -> pd.DataFrame:
    """Synthetic flows with the real UNSW-NB15 column layout, separable enough to learn from."""
    rng = np.random.default_rng(seed)
    cat = rng.choice(CATEGORIES, size=n)
    label = (cat != "Normal").astype(int)
    data: dict[str, object] = {"id": np.arange(1, n + 1)}
    for name, field in FlowRecord.model_fields.items():
        if name == "proto":
            data[name] = np.where(label == 1, "tcp", "udp")
        elif name == "service":
            data[name] = np.where(label == 1, "http", "-")
        elif name == "state":
            data[name] = np.where(label == 1, "FIN", "INT")
        elif field.annotation is float:
            data[name] = rng.normal(loc=label * 2.0, scale=1.0, size=n)
        else:
            data[name] = rng.integers(0, 5, size=n) + label * 3
    data["label"] = label
    data["attack_cat"] = cat
    return pd.DataFrame(data)


@pytest.fixture(scope="session")
def flows() -> pd.DataFrame:
    return make_flows()


@pytest.fixture(scope="session")
def model_path(tmp_path_factory, flows: pd.DataFrame):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    save_bundle(fit_bundle(flows), path)
    return path


@pytest.fixture
def valid_record(flows: pd.DataFrame) -> dict:
    row = flows[feature_columns(list(flows.columns))].head(1)
    return json.loads(row.to_json(orient="records"))[0]
