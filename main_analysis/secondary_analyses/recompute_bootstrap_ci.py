# BCa bootstrap 95% CIs for the final model (Table 1)
import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, accuracy_score

_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fusion_train_validate import (  # noqa: E402
    load_and_prepare, fuse_and_split, leakage_safe_impute, IPWStackingClassifier,
    OUTPUT_DIR, BASE_FEATURES, DERIVED_FEATURES, TARGET,
)

import __main__ as _main_mod  # noqa: E402
_main_mod.IPWStackingClassifier = IPWStackingClassifier

CKPT_PATH = os.path.join(OUTPUT_DIR, "fusion_stacking.pkl")
RESULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bootstrap_ci_new_model.json")
THRESHOLD = 0.59  # operating threshold reported in the manuscript


def bca_ci(y_true, y_score, metric_fn, n_boot=2000, alpha=0.05, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    theta_hat = metric_fn(y_true, y_score)

    boot_stats = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        try:
            stat = metric_fn(y_true[idx], y_score[idx])
            if not np.isnan(stat):
                boot_stats.append(stat)
        except Exception:
            pass
    boot_stats = np.array(boot_stats)

    if len(boot_stats) < 100:
        lo, hi = np.percentile(boot_stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return float(theta_hat), float(lo), float(hi)

    z0 = norm.ppf(np.clip(np.mean(boot_stats < theta_hat), 0.001, 0.999))
    jack_stats = np.array([
        metric_fn(np.delete(y_true, i), np.delete(y_score, i)) for i in range(n)
    ])
    jack_mean = jack_stats.mean()
    num = np.sum((jack_mean - jack_stats) ** 3)
    den = 6.0 * (np.sum((jack_mean - jack_stats) ** 2) ** 1.5)
    a = num / den if den != 0 else 0.0

    def adj_percentile(p):
        z_p = norm.ppf(p)
        return norm.cdf(z0 + (z0 + z_p) / (1 - a * (z0 + z_p)))

    lo_p = adj_percentile(alpha / 2)
    hi_p = adj_percentile(1 - alpha / 2)
    lo = np.percentile(boot_stats, 100 * np.clip(lo_p, 0, 1))
    hi = np.percentile(boot_stats, 100 * np.clip(hi_p, 0, 1))
    return float(theta_hat), float(lo), float(hi)


def auc_metric(y, p):
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, p)


def acc_metric_factory(threshold):
    def f(y, p):
        return accuracy_score(y, (p >= threshold).astype(int))
    return f


def main():
    print("=" * 70)
    print("BCa bootstrap 95% CIs for the final model (Table 1)")
    print("=" * 70)

    ckpt = joblib.load(CKPT_PATH)
    features = ckpt["features"]
    scaler = ckpt["scaler"]
    model = ckpt["model"]

    mimic, eicu = load_and_prepare()
    train_df, test_df, val_df, eicu_external = fuse_and_split(mimic, eicu)
    all_features = BASE_FEATURES + DERIVED_FEATURES + ["ps_k1", "ps_k2"]
    train_df, test_df, val_df, eicu_external, _ = leakage_safe_impute(
        train_df, test_df, val_df, eicu_external, all_features
    )

    def proba_for(df):
        X = df[features].fillna(0)
        Xs = pd.DataFrame(scaler.transform(X), columns=features, index=X.index)
        return model.predict_proba(Xs)[:, 1], df[TARGET].values

    results = {}
    acc_fn = acc_metric_factory(THRESHOLD)
    for name, df in [("internal_test", test_df), ("validation", val_df), ("external_eicu", eicu_external)]:
        p, y = proba_for(df)
        auc_hat, auc_lo, auc_hi = bca_ci(y, p, auc_metric)
        acc_hat, acc_lo, acc_hi = bca_ci(y, p, acc_fn)
        results[name] = {
            "n": int(len(y)),
            "auc": {"point": auc_hat, "ci95": [auc_lo, auc_hi]},
            "accuracy_at_0.59": {"point": acc_hat, "ci95": [acc_lo, acc_hi]},
        }
        print(f"\n[{name}] n={len(y)}")
        print(f"  AUC = {auc_hat:.4f} (95% CI {auc_lo:.4f}-{auc_hi:.4f})")
        print(f"  Accuracy(tau=0.59) = {acc_hat:.4f} (95% CI {acc_lo:.4f}-{acc_hi:.4f})")

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {RESULT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
