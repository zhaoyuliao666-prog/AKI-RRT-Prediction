import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import metrics
import model


def sim(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    lp = rng.normal(-1.5, 1.2, n)
    p = 1 / (1 + np.exp(-lp))
    y = rng.binomial(1, p)
    return y, p


def test_auc_matches_sklearn():
    y, p = sim(2000)
    assert abs(metrics.summary(y, p, 0.5)["auc"] - roc_auc_score(y, p)) < 1e-12


def test_calibration_of_perfect_predictions():
    y, p = sim()
    slope, intercept = metrics.calibration(y, p)
    assert abs(slope - 1) < 0.1 and abs(intercept) < 0.1


def test_calibration_detects_overprediction():
    y, p = sim()
    slope, intercept = metrics.calibration(y, np.clip(p * 2, 0, 0.99))
    assert intercept < -0.3


def test_delong_identical_predictions():
    y, p = sim(2000)
    r = metrics.delong(y, p, p)
    assert r["diff"] == 0 and r["p"] == 1.0


def test_delong_detects_better_model():
    y, p = sim(3000)
    noisy = p + np.random.default_rng(1).normal(0, 0.3, len(p))
    r = metrics.delong(y, p, noisy)
    assert r["diff"] > 0 and r["p"] < 0.05


def test_threshold_metrics():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1])
    m = metrics.summary(y, p, 0.5)
    assert m["sensitivity"] == 0.5 and m["specificity"] == 0.5 and m["ppv"] == 0.5


def test_stacking_model_handles_missing_values():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 6)), columns=[f"f{i}" for i in range(6)])
    X.iloc[::7, 2] = np.nan
    y = (X["f0"] + rng.normal(0, 1, 400) > 0.8).astype(int).to_numpy()
    ps_cols = ["f1", "f2"]
    for weighted in (True, False):
        m = model.RRTModel(features=list(X.columns), ps_features=ps_cols, weighted=weighted).fit(X, y)
        p = m.predict(X)
        assert p.shape == (400,) and np.all((p > 0) & (p < 1))
        assert roc_auc_score(y, p) > 0.7


def test_oof_predictions_cover_every_row():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "c"])
    y = (X["a"] > 0.5).astype(int).to_numpy()
    oof = model.oof_predict(lambda: model.make_baseline("lr", list(X.columns)), X, y, n_splits=3)
    assert oof.shape == (300,) and not np.isnan(oof).any()


def test_platt_and_youden():
    y, p = sim(5000)
    cal = model.fit_platt(y, np.clip(p * 1.8, 0.001, 0.999))
    q = cal(np.clip(p * 1.8, 0.001, 0.999))
    assert abs(q.mean() - y.mean()) < 0.01
    t = model.youden_threshold(y, p)
    assert 0 < t < 1
