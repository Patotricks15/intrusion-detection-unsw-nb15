from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ids_unsw.data import NORMAL_CLASS, load_dataset
from ids_unsw.features import build_preprocessor, feature_columns

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_MODEL_PATH = Path("models/model.joblib")
SEED = 42
ATTACK_THRESHOLD = 0.5


@dataclass
class ModelBundle:
    feature_columns: list[str]
    binary: Pipeline
    multiclass: Pipeline


def split(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split on the attack category, so every class appears in both parts."""
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["attack_cat"], random_state=SEED
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def make_model(columns: list[str], class_weight: dict[str, float] | None = None) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(columns)),
            (
                "model",
                LGBMClassifier(
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=63,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    class_weight=class_weight,
                    n_jobs=4,
                    random_state=SEED,
                    verbose=-1,
                ),
            ),
        ]
    )


def sqrt_balanced_weights(labels: pd.Series) -> dict[str, float]:
    """Class weights proportional to sqrt(majority / class count); full balancing over-weights rare classes."""
    counts = labels.value_counts()
    return {str(cls): float(np.sqrt(counts.max() / n)) for cls, n in counts.items()}


def fit_bundle(train_df: pd.DataFrame) -> ModelBundle:
    columns = feature_columns(list(train_df.columns))
    X = train_df[columns]
    binary = make_model(columns).fit(X, train_df["label"])
    multiclass = make_model(columns, sqrt_balanced_weights(train_df["attack_cat"])).fit(X, train_df["attack_cat"])
    return ModelBundle(feature_columns=columns, binary=binary, multiclass=multiclass)


def predict_frame(bundle: ModelBundle, X: pd.DataFrame) -> pd.DataFrame:
    """Binary attack decision plus the most likely non-Normal category for flagged rows."""
    X = X[bundle.feature_columns]
    prob_attack = bundle.binary.predict_proba(X)[:, 1]

    classes = np.asarray(bundle.multiclass.classes_)
    scores = bundle.multiclass.predict_proba(X)
    scores[:, classes == NORMAL_CLASS] = -np.inf
    best_attack = classes[scores.argmax(axis=1)]

    is_attack = prob_attack >= ATTACK_THRESHOLD
    return pd.DataFrame(
        {
            "attack": is_attack,
            "attack_category": np.where(is_attack, best_attack, NORMAL_CLASS),
            "probability_attack": prob_attack,
        },
        index=X.index,
    )


def save_bundle(bundle: ModelBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: Path) -> ModelBundle:
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}. Train it first with `python -m ids_unsw.train`."
        )
    return joblib.load(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the UNSW-NB15 intrusion detection models.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args(argv)

    train_df, _ = split(load_dataset(args.raw_dir))
    bundle = fit_bundle(train_df)
    save_bundle(bundle, args.model_path)
    print(f"Trained on {len(train_df)} rows; saved model to {args.model_path}")


if __name__ == "__main__":
    main()
