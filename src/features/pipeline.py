"""Leakage-safe feature pipeline for S6E12 (employee attrition).

Usage (always inside CV folds, fit on the training fold only):

    from src.features.pipeline import build_pipeline
    pipe = build_pipeline(family="tree")      # or "linear"
    Xtr = pipe.fit_transform(X_train_fold, y_train_fold)
    Xva = pipe.transform(X_valid_fold)

`X` is the raw frame (with or without `id`/`attrition`; both are ignored). `y` is 0/1.

Stateless steps: FeatureBuilder (row-wise arithmetic and flags).
Fitted steps (learn only from the training fold): RareGrouper, Winsorizer, StandardScaler,
OneHotEncoder, TargetEncoder (sklearn; cross-fitted inside fit_transform).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

SEED = 42
ID_COL = "id"
TARGET = "attrition"

NUMERIC = [
    "age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
    "years_at_company", "total_working_years", "years_since_promotion", "num_prior_companies",
    "commute_minutes", "overtime_hours_per_week", "business_travel_days_per_year",
    "training_hours", "manager_support_score", "burnout_score", "engagement_score",
    "work_life_balance_score", "performance_rating", "last_review_score", "perceived_ai_job_risk",
]
BOOL = ["uses_ai_tools_at_work"]
ONEHOT_CATS = ["gender", "marital_status", "education_level", "department", "work_mode"]
TARGET_ENC_CATS = ["job_role"]  # 25 levels -> out-of-fold target encoding
RAW_COLUMNS = NUMERIC + BOOL + ONEHOT_CATS + TARGET_ENC_CATS

# Derived feature groups: name -> columns it creates (all row-wise, no fitted state).
GROUPS: dict[str, list[str]] = {
    "consistency": [
        "flag_tenure_gt_career", "flag_promo_gt_tenure", "flag_prior_no_pretenure",
        "flag_career_start_too_young", "n_consistency_flags", "career_gap", "age_at_hire",
    ],
    "wellbeing": [
        "burnout_minus_engagement", "wellbeing_index", "burnout_over_support",
        "overtime_x_burnout",
    ],
    "tenure_comp": [
        "promo_stall_ratio", "income_per_level", "income_per_career_year", "tenure_frac",
    ],
}
ALL_GROUPS = tuple(GROUPS)
# Default = only the groups with a documented reason to be in. The other groups showed no
# measurable lift in reports/features/sanity_check.txt and are opt-in via build_pipeline(groups=...).
DEFAULT_GROUPS = ("consistency",)


def _to_int_bool(s: pd.Series) -> pd.Series:
    """Robustly turn a bool / 'True'/'False' string / 0-1 column into int8."""
    if s.dtype == bool:
        return s.astype("int8")
    if pd.api.types.is_numeric_dtype(s):
        return (s.astype(float) > 0).astype("int8")
    return s.astype(str).str.strip().str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0}).astype("int8")


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless: select raw columns, cast dtypes, add derived feature groups."""

    def __init__(self, groups=DEFAULT_GROUPS):
        self.groups = groups

    def fit(self, X, y=None):
        missing = [c for c in RAW_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        return self

    def transform(self, X):
        d = X[RAW_COLUMNS].copy()
        for c in NUMERIC:
            d[c] = d[c].astype("float64")
        for c in BOOL:
            d[c] = _to_int_bool(d[c])
        # pandas 3 loads strings as dtype `str`; use plain object so sklearn encoders behave.
        for c in ONEHOT_CATS + TARGET_ENC_CATS:
            d[c] = d[c].astype(object)

        g = set(self.groups)
        yac, twy, ysp = d["years_at_company"], d["total_working_years"], d["years_since_promotion"]
        if "consistency" in g:
            gap = twy - yac
            d["flag_tenure_gt_career"] = (yac > twy).astype("int8")
            d["flag_promo_gt_tenure"] = (ysp > yac).astype("int8")
            d["flag_prior_no_pretenure"] = ((d["num_prior_companies"] > 0) & (gap <= 0)).astype("int8")
            d["flag_career_start_too_young"] = (twy > d["age"] - 14).astype("int8")
            d["n_consistency_flags"] = (
                d["flag_tenure_gt_career"] + d["flag_promo_gt_tenure"]
                + d["flag_prior_no_pretenure"] + d["flag_career_start_too_young"]
            ).astype("int8")
            d["career_gap"] = gap
            d["age_at_hire"] = d["age"] - yac
        if "wellbeing" in g:
            b, e = d["burnout_score"], d["engagement_score"]
            d["burnout_minus_engagement"] = b - e
            d["wellbeing_index"] = e + d["manager_support_score"] + d["work_life_balance_score"] - b
            d["burnout_over_support"] = b / d["manager_support_score"].clip(lower=1.0)
            d["overtime_x_burnout"] = d["overtime_hours_per_week"] * b
        if "tenure_comp" in g:
            d["promo_stall_ratio"] = ysp / (yac + 1.0)
            d["income_per_level"] = d["monthly_income"] / d["job_level"].clip(lower=1.0)
            d["income_per_career_year"] = d["monthly_income"] / (twy + 1.0)
            d["tenure_frac"] = yac / (twy + 1.0)
        return d.replace([np.inf, -np.inf], np.nan)  # defensive; none expected

    def get_feature_names_out(self, input_features=None):
        derived = [c for g in self.groups for c in GROUPS[g]]
        return np.array(RAW_COLUMNS + derived, dtype=object)


class RareGrouper(BaseEstimator, TransformerMixin):
    """Collapse categories with train-fold frequency < min_frac (and unseen levels) to 'Other'."""

    def __init__(self, min_frac=0.01):
        self.min_frac = min_frac

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.keep_ = {}
        for c in self.columns_:
            freq = X[c].astype(object).value_counts(normalize=True)
            self.keep_[c] = set(freq[freq >= self.min_frac].index)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in self.columns_:
            col = X[c].astype(object)
            X[c] = col.where(col.isin(self.keep_[c]), "Other").astype(object)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_, dtype=object)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to train-fold quantiles [lo, hi]. Used for the linear family only."""

    def __init__(self, lo=0.001, hi=0.999):
        self.lo = lo
        self.hi = hi

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.lower_ = X.quantile(self.lo).to_numpy()
        self.upper_ = X.quantile(self.hi).to_numpy()
        return self

    def transform(self, X):
        return np.clip(pd.DataFrame(X).to_numpy(dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_, dtype=object)


def build_pipeline(family: str = "tree", groups=DEFAULT_GROUPS, te_cv: int = 5) -> Pipeline:
    """family='tree'  : numeric passthrough (no scaling/clipping), for HistGB / RF / ExtraTrees.
    family='linear': winsorize + standardize numerics, for logistic regression / kNN / MLP.
    Both: one-hot low-cardinality categoricals (rare levels -> 'Other'), out-of-fold target
    encoding of job_role. Output is a float DataFrame with stable column names."""
    if family not in ("tree", "linear"):
        raise ValueError("family must be 'tree' or 'linear'")
    groups = tuple(groups)
    derived = [c for g in groups for c in GROUPS[g]]
    num_cols = NUMERIC + derived + BOOL  # bool already int8 0/1; scaled too for linear (harmless)

    if family == "linear":
        num_tf = Pipeline([("clip", Winsorizer()), ("scale", StandardScaler())])
    else:
        num_tf = "passthrough"

    onehot = Pipeline([
        ("rare", RareGrouper(min_frac=0.01)),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)),
    ])
    te = Pipeline([
        ("rare", RareGrouper(min_frac=0.001)),
        ("te", TargetEncoder(target_type="binary", smooth="auto",
                             cv=StratifiedKFold(te_cv, shuffle=True, random_state=SEED))),
    ])
    prep = ColumnTransformer(
        [("num", num_tf, num_cols), ("cat", onehot, ONEHOT_CATS), ("te", te, TARGET_ENC_CATS)],
        remainder="drop", verbose_feature_names_out=False,
    )
    pipe = Pipeline([("build", FeatureBuilder(groups=groups)), ("prep", prep)])
    pipe.set_output(transform="pandas")
    return pipe
