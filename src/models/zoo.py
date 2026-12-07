"""Model families. Every model is one sklearn Pipeline([features, estimator]) so the feature
pipeline is refit on each training fold (inner folds included): fit -> fit_transform, predict -> transform."""
from __future__ import annotations
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer
from src.features.pipeline import build_pipeline

SEED = 42
SPLINE_COLS = ["age", "monthly_income", "years_at_company", "overtime_hours_per_week",
               "manager_support_score", "burnout_score", "engagement_score", "work_life_balance_score"]

DEFAULTS = {
    "logreg": dict(C=1.0, spline=False),
    "logreg_spline": dict(C=0.3, spline=True),
    "hgb": dict(learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, max_iter=400),
    "et": dict(n_estimators=100, min_samples_leaf=30, max_features=0.5, max_depth=None),
    "mlp": dict(h1=64, h2=32, alpha=1e-3, lr=1e-3),
}
FAMILY = {"logreg": "linear", "logreg_spline": "linear", "hgb": "tree", "et": "tree", "mlp": "linear"}


def _est(name, p):
    if name in ("logreg", "logreg_spline"):
        lr = LogisticRegression(C=p["C"], max_iter=300, random_state=SEED)
        if p.get("spline"):
            sp = ColumnTransformer(
                [("sp", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), SPLINE_COLS)],
                remainder="passthrough", verbose_feature_names_out=False)
            sp.set_output(transform="pandas")
            return Pipeline([("spline", sp), ("lr", lr)])
        return lr
    if name == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=p["learning_rate"], max_leaf_nodes=int(p["max_leaf_nodes"]),
            min_samples_leaf=int(p["min_samples_leaf"]), l2_regularization=p["l2_regularization"],
            max_iter=int(p["max_iter"]), early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=20, random_state=SEED)
    if name == "et":
        return ExtraTreesClassifier(
            n_estimators=int(p["n_estimators"]), min_samples_leaf=int(p["min_samples_leaf"]),
            max_features=p["max_features"], max_depth=p.get("max_depth"), n_jobs=-1, random_state=SEED)
    if name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(int(p["h1"]), int(p["h2"])), alpha=p["alpha"], learning_rate_init=p["lr"],
            batch_size=1024, early_stopping=True, n_iter_no_change=4, max_iter=40, random_state=SEED)
    raise ValueError(name)


def make_model(name: str, params: dict | None = None) -> Pipeline:
    p = {**DEFAULTS[name], **(params or {})}
    return Pipeline([("features", build_pipeline(family=FAMILY[name])), ("model", _est(name, p))])


def suggest(name, trial):
    if name in ("logreg", "logreg_spline"):
        return dict(C=trial.suggest_float("C", 1e-3, 10, log=True), spline=name == "logreg_spline")
    if name == "hgb":
        return dict(learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                    max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 8, 63),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 20, 400, log=True),
                    l2_regularization=trial.suggest_float("l2_regularization", 1e-2, 30, log=True),
                    max_iter=400)
    if name == "et":
        return dict(n_estimators=100, min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 150, log=True),
                    max_features=trial.suggest_float("max_features", 0.2, 0.9), max_depth=None)
    if name == "mlp":
        return dict(h1=trial.suggest_categorical("h1", [32, 64, 128]), h2=trial.suggest_categorical("h2", [16, 32]),
                    alpha=trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
                    lr=trial.suggest_float("lr", 3e-4, 5e-3, log=True))
    raise ValueError(name)
