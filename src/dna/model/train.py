"""Model training: logistic regression baseline, then LightGBM.

Data split (time-based, from Phase 2):
    train  earliest 70%   fit the models
    valid  next 15%       early stopping, hyperparameter choice, flag threshold
    test   latest 15%     reported once, never used for any choice
"""
from __future__ import annotations

import itertools
import warnings

import lightgbm as lgb
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dna.model.data import to_lgb_frame

SEED = 42
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")


def train_baseline(train, num, cat) -> Pipeline:
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cat),
    ])
    model = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=2000))])
    model.fit(train[num + cat], train["target_dna"])
    return model


GRID = {
    "num_leaves": [15, 31, 63],
    "min_child_samples": [50, 200],
    "learning_rate": [0.03],
}


# more past DNAs, or more times turned away for lateness, never lowers risk
MONOTONE_UP = ["prior_dnas", "prior_dna_rate", "clinic_dna_rate_90d", "prior_turned_away"]


def train_lightgbm(train, valid, num, cat, grid: dict | None = None, log=print, monotone: bool = False):
    """Small grid search; each candidate uses early stopping on the validation set.

    monotone=True forces risk to rise (never fall) with a patient's past DNAs and the clinic's DNA rate.
    That keeps extrapolation sensible for serial non-attenders and makes explanations consistent."""
    grid = grid or GRID
    Xtr, cats = to_lgb_frame(train, num, cat)
    Xva, _ = to_lgb_frame(valid, num, cat, cats)
    ytr, yva = train["target_dna"], valid["target_dna"]

    results, best = [], None
    keys = list(grid)
    for values in itertools.product(*grid.values()):
        params = dict(zip(keys, values))
        mono = [1 if c in MONOTONE_UP else 0 for c in num + cat] if monotone else None
        m = lgb.LGBMClassifier(
            n_estimators=3000, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=SEED, verbose=-1, monotone_constraints=mono,
            monotone_constraints_method="advanced" if monotone else "basic", **params)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        p = m.predict_proba(Xva, num_iteration=m.best_iteration_)[:, 1]
        r = {**params, "best_iteration": m.best_iteration_, "valid_auc": roc_auc_score(yva, p),
             "valid_logloss": log_loss(yva, p)}
        results.append(r)
        log(f"    {params} -> trees={r['best_iteration']}, valid AUC={r['valid_auc']:.4f}, "
            f"logloss={r['valid_logloss']:.4f}")
        if best is None or r["valid_logloss"] < best[1]["valid_logloss"]:
            best = (m, r)
    return best[0], cats, best[1], results


def predict_lgb(model, df, num, cat, cats) -> np.ndarray:
    X, _ = to_lgb_frame(df, num, cat, cats)
    return model.predict_proba(X, num_iteration=model.best_iteration_)[:, 1]


def capacity_threshold(p_valid: np.ndarray, flag_share: float) -> float:
    """Threshold that flags `flag_share` of appointments on the validation set."""
    return float(np.quantile(p_valid, 1 - flag_share))
