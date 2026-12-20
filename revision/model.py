# Stacked ensemble with propensity reweighting (a predictive choice, not causal), baselines, recalibration
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 2026
COST_RATIO = 1.5
TRIM = (0.1, 0.9)
PS_FEATURES = {"landmark": ["bun_k2", "ph_k2", "pot_k2", "uo_k2", "lactate_k2", "bicarb_k2"],
               "onset": ["bun_k1", "ph_k1", "pot_k1", "uo_k1", "lactate_k1", "bicarb_k1"]}
BASE_NAMES = ["lgb", "xgb", "rf", "catboost", "extra_trees"]


def scale_pos_weight(y):
    y = np.asarray(y)
    return min((y == 0).sum() / max(1, (y == 1).sum()) * COST_RATIO, 10.0)


def base_estimator(name, scale_pos):
    if name == "lgb":
        return lgb.LGBMClassifier(n_estimators=100, max_depth=5, min_child_samples=20,
                                  colsample_bytree=0.7, subsample=0.8, subsample_freq=5,
                                  reg_alpha=0.1, reg_lambda=1.0, scale_pos_weight=scale_pos,
                                  random_state=SEED, verbose=-1, n_jobs=4)
    if name == "xgb":
        return xgb.XGBClassifier(n_estimators=100, max_depth=5, subsample=0.8, colsample_bytree=0.7,
                                 reg_alpha=0.1, reg_lambda=1.0, min_child_weight=5,
                                 scale_pos_weight=scale_pos, random_state=SEED, verbosity=0, n_jobs=4)
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=8,
                                      class_weight={0: 1, 1: COST_RATIO}, random_state=SEED, n_jobs=4)
    if name == "catboost":
        return CatBoostClassifier(depth=4, iterations=200, learning_rate=0.05, l2_leaf_reg=5.0,
                                  random_seed=SEED, verbose=0, auto_class_weights="Balanced",
                                  thread_count=4, allow_writing_files=False)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=200, max_depth=6, min_samples_leaf=20,
                                    class_weight="balanced", random_state=SEED, n_jobs=4)
    raise ValueError(name)


def overlap_weights(y, ps, trim=TRIM):
    # Stabilized inverse weights with overlap trimming (weight 0 outside [lo, hi])
    y = np.asarray(y); ps = np.asarray(ps, float)
    p1 = y.mean()
    inside = (ps >= trim[0]) & (ps <= trim[1])
    psc = np.clip(ps, *trim)
    w = np.where(y == 1, p1 / psc, (1 - p1) / (1 - psc))
    w = np.where(inside, w, 0.0)
    return w / w[w > 0].mean()


class IPWStackingClassifier:
    # 5-fold out-of-fold stacking; weights apply only to the logistic meta-learner

    def __init__(self, estimators, final_estimator, cv=5, weighted=True):
        self.estimators, self.final_estimator = estimators, final_estimator
        self.cv, self.weighted = cv, weighted

    def fit(self, X, y, ps=None):
        self.fitted_estimators_ = [clone(est).fit(X, y) for _, est in self.estimators]
        folds = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=SEED)
        meta = np.column_stack([
            cross_val_predict(clone(est), X, y, cv=folds, method="predict_proba")[:, 1]
            for _, est in self.estimators])
        w = overlap_weights(y, ps) if self.weighted else None
        self.final_estimator.fit(meta, y, sample_weight=w)
        return self

    def base_predict(self, X):
        return np.column_stack([e.predict_proba(X)[:, 1] for e in self.fitted_estimators_])

    def predict_proba(self, X):
        return self.final_estimator.predict_proba(self.base_predict(X))


class RRTModel:
    # Propensity model + stacked ensemble on a fixed predictor list

    def __init__(self, features, ps_features, weighted=True, cv=5):
        self.features, self.ps_features = list(features), list(ps_features)
        self.weighted, self.cv = weighted, cv

    def fit(self, X, y):
        y = np.asarray(y)
        self.ps_model_ = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                       LogisticRegression(max_iter=1000)).fit(X[self.ps_features], y)
        ps = self.ps_model_.predict_proba(X[self.ps_features])[:, 1]
        sp = scale_pos_weight(y)
        self.stack_ = IPWStackingClassifier(
            [(n, base_estimator(n, sp)) for n in BASE_NAMES],
            LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=SEED),
            cv=self.cv, weighted=self.weighted).fit(X[self.features], y, ps)
        return self

    def predict(self, X):
        return self.stack_.predict_proba(X[self.features])[:, 1]


class Baseline:
    # Single learner on the same predictors (fit/predict on DataFrames)

    def __init__(self, name, features):
        self.name, self.features = name, list(features)

    def fit(self, X, y):
        y = np.asarray(y)
        if self.name == "lr":
            est = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                LogisticRegression(max_iter=2000))
        elif self.name == "mlp":
            est = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                                              max_iter=500, random_state=SEED))
        else:
            est = base_estimator(self.name, scale_pos_weight(y))
        self.est_ = est.fit(X[self.features], y)
        return self

    def predict(self, X):
        return self.est_.predict_proba(X[self.features])[:, 1]


def make_baseline(name, features):
    return Baseline(name, features)


def oof_predict(factory, X, y, n_splits=5, seed=SEED):
    # Out-of-fold predictions of a freshly built model per fold (stratified K-fold)
    y = np.asarray(y)
    oof = np.full(len(y), np.nan)
    for tr, te in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y):
        oof[te] = factory().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return oof


def fit_platt(y, p):
    # Logistic recalibration on the logit of the raw probability; returns a mapping function
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression(penalty=None, max_iter=1000).fit(lp[:, None], np.asarray(y))
    a, b = float(lr.intercept_[0]), float(lr.coef_[0, 0])

    def cal(q):
        lq = np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
        return 1 / (1 + np.exp(-(a + b * lq)))

    cal.params = {"intercept": a, "slope": b}
    return cal


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    i = int(np.argmax(tpr - fpr))
    return float(min(thr[i], 1.0))
