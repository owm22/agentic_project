"""Shared helpers for EDA scripts (S6E12 employee attrition)."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

SEED = 42
DATA_DIR = "data"
OUT_DIR = "reports/eda"

ID_COL = "id"
TARGET = "attrition"

# Columns the steering flags as ordinal-looking / boolean for explicit treatment.
ORDINAL_LOOKING = ["job_level", "education_level", "stock_option_level", "performance_rating"]
BOOL_COL = "uses_ai_tools_at_work"

NOMINAL_CATS = ["gender", "marital_status", "department", "job_role", "work_mode"]


def load_train(nrows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), nrows=nrows)
    if TARGET in df.columns and not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype("int8")
    return df


def load_test(nrows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, "test.csv"), nrows=nrows)


def stratified_sample(df: pd.DataFrame, n: int = 50_000, seed: int = SEED) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    frac = n / len(df)
    parts = []
    for _, g in df.groupby(TARGET):
        parts.append(g.sample(frac=frac, random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (ID_COL, TARGET)]


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    feats = feature_columns(df)
    return [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]


def categorical_feature_columns(df: pd.DataFrame) -> list[str]:
    feats = feature_columns(df)
    return [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
