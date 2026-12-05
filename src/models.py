"""Model zoo: baselines, linear, gradient-boosted trees, MLP."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

SEED = 0
LGB_PARAMS = dict(objective="multiclass", num_class=5, learning_rate=0.05,
                  num_leaves=63, min_child_samples=50, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  n_estimators=3000, random_state=SEED, verbose=-1, n_jobs=4)


def fit_majority(X, y, **_):
    return DummyClassifier(strategy="prior").fit(X, y)


def fit_logreg(X, y, **_):
    return LogisticRegression(max_iter=2000, C=1.0, n_jobs=4).fit(X, y)


def fit_mlp(X, y, **_):
    return MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-4, batch_size=512,
                         learning_rate_init=1e-3, early_stopping=True,
                         validation_fraction=0.1, n_iter_no_change=8, max_iter=200,
                         random_state=SEED).fit(X, y)


def fit_lgbm(X, y, X_val=None, y_val=None, params=None):
    m = lgb.LGBMClassifier(**{**LGB_PARAMS, **(params or {})})
    kw = {}
    if X_val is not None:
        kw = dict(eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.fit(X, y, **kw)


def fit_xgb(X, y, X_val=None, y_val=None, **_):
    m = xgb.XGBClassifier(objective="multi:softprob", tree_method="hist",
                          enable_categorical=True, max_cat_to_onehot=16,
                          learning_rate=0.05, max_depth=7, min_child_weight=5,
                          subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                          n_estimators=3000, early_stopping_rounds=100,
                          eval_metric="mlogloss", random_state=SEED, n_jobs=4)
    return m.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
