from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ids_unsw.data import NORMAL_CLASS, TEST_FILE, TRAIN_FILE, clean, load_dataset


def test_clean_drops_id_and_fills_normal_category() -> None:
    raw = pd.DataFrame(
        {
            "id": [1, 2],
            "label": [0, 1],
            "attack_cat": [" ", "Fuzzers "],
        }
    )
    out = clean(raw)

    assert "id" not in out.columns
    assert out["attack_cat"].tolist() == [NORMAL_CLASS, "Fuzzers"]
    assert out["label"].tolist() == [0, 1]


def test_clean_rejects_label_category_mismatch() -> None:
    raw = pd.DataFrame({"id": [1], "label": [1], "attack_cat": [NORMAL_CLASS]})
    with pytest.raises(ValueError, match="disagree"):
        clean(raw)


def test_load_dataset_combines_train_and_test_files(tmp_path: Path) -> None:
    train = pd.DataFrame({"id": [1, 2], "label": [0, 1], "attack_cat": ["Normal", "DoS"], "dur": [0.1, 0.2]})
    test = pd.DataFrame({"id": [3], "label": [1], "attack_cat": ["Exploits"], "dur": [0.3]})
    train.to_csv(tmp_path / TRAIN_FILE, index=False)
    test.to_csv(tmp_path / TEST_FILE, index=False)

    df = load_dataset(tmp_path)

    assert len(df) == 3
    assert "id" not in df.columns
    assert df["label"].sum() == 2
