"""
PropVal Analytics — Starter Data Validation & Preprocessing Module
==================================================================
Provides schema validation, null checks, and the shared scikit-learn
preprocessing transformer so preprocessing always travels inside the
serialized model Pipeline.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN = "MedHouseVal"


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate column schema, non-empty shape, null values, and numeric dtypes."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    expected = FEATURE_COLUMNS + ([TARGET_COLUMN] if require_target else [])
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    null_counts = df[expected].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values detected in columns: {cols_with_nulls}")

    non_numeric = [
        col for col in expected if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric columns detected: {non_numeric}")

    # Domain-range assertions (Milestone 1 - Airflow validation gate).
    _check_domain_ranges(df)


DOMAIN_RANGES: dict[str, Tuple[float, float]] = {
    # column: (inclusive lower bound, inclusive upper bound)
    "MedInc": (0.0001, 25.0),
    "HouseAge": (0.0, 100.0),
    "AveRooms": (0.0001, 200.0),
    "AveBedrms": (0.0001, 50.0),
    "Population": (1.0, 50000.0),
    "AveOccup": (0.0001, 1500.0),
    "Latitude": (32.0, 42.5),
    "Longitude": (-125.0, -114.0),
}


def _check_domain_ranges(df: pd.DataFrame) -> None:
    """Raise ValueError if any feature falls outside its realistic domain range."""
    violations: dict[str, int] = {}
    for col, (low, high) in DOMAIN_RANGES.items():
        if col not in df.columns:
            continue
        bad = int(((df[col] < low) | (df[col] > high)).sum())
        if bad:
            violations[col] = bad
    if violations:
        raise ValueError(
            "Domain-range violations detected (column -> offending row count): "
            f"{violations}. Expected ranges: {DOMAIN_RANGES}"
        )


def summarize_dataframe(df: pd.DataFrame) -> dict:
    """Small, XCom-friendly dataset summary (row/col counts + target statistics)."""
    summary = {"rows": int(len(df)), "columns": int(df.shape[1])}
    if TARGET_COLUMN in df.columns:
        summary["target_mean"] = round(float(df[TARGET_COLUMN].mean()), 6)
        summary["target_std"] = round(float(df[TARGET_COLUMN].std()), 6)
        summary["target_min"] = round(float(df[TARGET_COLUMN].min()), 6)
        summary["target_max"] = round(float(df[TARGET_COLUMN].max()), 6)
    return summary


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Validate a labeled DataFrame and return ordered (X, y)."""
    validate_dataframe(df, require_target=True)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor() -> Pipeline:
    """Return a reusable scikit-learn preprocessing pipeline for numeric features."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )