from __future__ import annotations

from pathlib import Path

import pandas as pd

TRAIN_FILE = "UNSW_NB15_training-set.csv"
TEST_FILE = "UNSW_NB15_testing-set.csv"
ID_COLUMN = "id"
NORMAL_CLASS = "Normal"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the identifier, normalise the attack category and check label consistency."""
    missing = {"label", "attack_cat"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.drop(columns=[ID_COLUMN], errors="ignore").copy()
    if not out["label"].isin([0, 1]).all():
        raise ValueError("Column 'label' must contain only 0 or 1")
    out["label"] = out["label"].astype(int)

    attack_cat = out["attack_cat"].fillna("").astype(str).str.strip()
    out["attack_cat"] = attack_cat.mask((out["label"] == 0) & (attack_cat == ""), NORMAL_CLASS)

    bad_attack = (out["label"] == 1) & out["attack_cat"].isin(["", NORMAL_CLASS])
    bad_normal = (out["label"] == 0) & (out["attack_cat"] != NORMAL_CLASS)
    if bad_attack.any() or bad_normal.any():
        raise ValueError(
            f"'label' and 'attack_cat' disagree in {int(bad_attack.sum() + bad_normal.sum())} rows"
        )
    return out


def load_dataset(raw_dir: Path) -> pd.DataFrame:
    """Load the official UNSW-NB15 training and testing sets as one cleaned frame."""
    frames = [pd.read_csv(raw_dir / name) for name in (TRAIN_FILE, TEST_FILE)]
    return clean(pd.concat(frames, ignore_index=True))
