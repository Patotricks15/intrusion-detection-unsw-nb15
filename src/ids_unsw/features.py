from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES = ("proto", "service", "state")
EXCLUDED_COLUMNS = frozenset({"id", "label", "attack_cat"})


def feature_columns(columns: list[str]) -> list[str]:
    """Return model inputs: every column except identifiers and label-derived columns."""
    return [c for c in columns if c not in EXCLUDED_COLUMNS]


def build_preprocessor(columns: list[str], scale_numeric: bool = False) -> ColumnTransformer:
    numeric = [c for c in columns if c not in CATEGORICAL_FEATURES]
    numeric_step = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric_step, numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL_FEATURES)),
        ],
        verbose_feature_names_out=False,
    )
