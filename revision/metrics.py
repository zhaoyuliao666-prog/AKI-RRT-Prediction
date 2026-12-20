# Discrimination, calibration, classification and clinical-utility metrics
import numpy as np
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration(y, p):
    # Calibration slope and calibration-in-the-large
    y = np.asarray(y)
    lp = _logit(p)
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    intercept = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return float(slope), float(intercept)


def threshold_metrics(y, p, thr):
    y = np.asarray(y)
    pred = np.asarray(p) >= thr
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1)); tn = np.sum(~pred & (y == 0))
    div = lambda a, b: float(a / b) if b else float("nan")
    sens, ppv = div(tp, tp + fn), div(tp, tp + fp)
    return {"threshold": float(thr), "sensitivity": sens, "specificity": div(tn, tn + fp),
            "ppv": ppv, "npv": div(tn, tn + fn), "accuracy": div(tp + tn, len(y)),
            "f1": div(2 * sens * ppv, sens + ppv) if sens == sens and ppv == ppv else float("nan"),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def summary(y, p, thr):
    y = np.asarray(y); p = np.asarray(p, float)
    slope, intercept = calibration(y, p)
    out = {"n": int(len(y)), "events": int(y.sum()), "prevalence": float(y.mean()),
           "auc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
           "brier": float(np.mean((p - y) ** 2)), "cal_slope": slope, "cal_intercept": intercept,
           "mean_pred": float(p.mean()), "oe_ratio": float(y.mean() / p.mean())}
    out.update(threshold_metrics(y, p, thr))
    return out


def _delong_components(y, preds):
    y = np.asarray(y)
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.vstack([stats.rankdata(r) for r in pos])
    ty = np.vstack([stats.rankdata(r) for r in neg])
    tz = np.vstack([stats.rankdata(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def auc_ci(y, p):
    # AUC with DeLong 95% CI
    aucs, cov = _delong_components(y, np.asarray(p, float)[None, :])
    se = float(np.sqrt(cov[0, 0]))
    return float(aucs[0]), float(aucs[0] - 1.96 * se), float(aucs[0] + 1.96 * se)


def delong(y, p1, p2):
    # Paired DeLong test of AUC(p1) - AUC(p2)
    aucs, cov = _delong_components(y, np.vstack([np.asarray(p1, float), np.asarray(p2, float)]))
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    if var <= 1e-15:
        return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": diff,
                "lo": diff, "hi": diff, "z": 0.0, "p": 1.0}
    se = np.sqrt(var)
    z = diff / se
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": diff,
            "lo": diff - 1.96 * se, "hi": diff + 1.96 * se, "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z)))}


def bootstrap_ci(y, p, fn, n_boot=2000, seed=2026):
    # BCa bootstrap 95% CI of fn(y, p) (resampling patients)
    res = stats.bootstrap((np.asarray(y), np.asarray(p, float)), lambda a, b: fn(a, b),
                          paired=True, vectorized=False, n_resamples=n_boot, method="BCa",
                          random_state=seed)
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def net_benefit(y, p, thresholds):
    # Decision-curve net benefit of the model, treat-all and treat-none
    y = np.asarray(y); p = np.asarray(p, float); n = len(y); prev = y.mean()
    rows = []
    for t in thresholds:
        pred = p >= t
        tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
        w = t / (1 - t)
        rows.append({"threshold": float(t), "model": float(tp / n - fp / n * w),
                     "treat_all": float(prev - (1 - prev) * w), "treat_none": 0.0})
    return rows
