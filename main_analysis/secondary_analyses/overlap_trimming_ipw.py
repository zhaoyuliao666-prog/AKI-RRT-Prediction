# Overlap trimming [0.1, 0.9] versus clipped weights for the meta-learner
import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.base import clone

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fusion_train_validate import (  # noqa: E402
    load_and_prepare, fuse_and_split, leakage_safe_impute, compute_propensity_scores,
    IPWStackingClassifier, TARGET, OUTPUT_DIR, BASE_FEATURES, DERIVED_FEATURES,
)
from add_mlp_base_learner import build_5_tree_learners  # noqa: E402  same tree learners as the main model

import __main__ as _main_mod  # noqa: E402
_main_mod.IPWStackingClassifier = IPWStackingClassifier

CKPT_PATH = os.path.join(OUTPUT_DIR, "fusion_stacking.pkl")
RESULT_PATH = os.path.join(OUTPUT_DIR, "overlap_trimming_experiment.json")


def clipped_weights(y, ps):
    # Clipped weights, as in IPWStackingClassifier.fit of the earlier version
    p_t1, p_t0 = y.mean(), 1 - y.mean()
    ps_c = np.clip(ps, 0.05, 0.95)
    w = np.where(y == 1, p_t1 / ps_c, p_t0 / (1 - ps_c))
    w = np.clip(w, 0.1, 10.0)
    return w / w.mean()


def trimmed_weights(y, ps, lo=0.1, hi=0.9):
    # Overlap trimming: weight 0 for propensities outside [lo, hi]
    p_t1, p_t0 = y.mean(), 1 - y.mean()
    in_overlap = (ps >= lo) & (ps <= hi)
    ps_c = np.clip(ps, lo, hi)
    w = np.where(y == 1, p_t1 / ps_c, p_t0 / (1 - ps_c))
    w = np.where(in_overlap, w, 0.0)
    nonzero_mean = w[w > 0].mean() if (w > 0).any() else 1.0
    return w / nonzero_mean, in_overlap


def main():
    print("=" * 70)
    print("Overlap trimming versus clipped weights")
    print("=" * 70)

    ckpt = joblib.load(CKPT_PATH)
    features = ckpt["features"]

    mimic, eicu = load_and_prepare()
    train_df, test_df, val_df, eicu_external = fuse_and_split(mimic, eicu)
    all_features = BASE_FEATURES + DERIVED_FEATURES + ["ps_k1", "ps_k2"]
    train_df, test_df, val_df, eicu_external, _ = leakage_safe_impute(
        train_df, test_df, val_df, eicu_external, all_features
    )
    compute_propensity_scores(train_df, test_df, val_df, eicu_external)

    X_train = train_df[features].fillna(0)
    y_train = train_df[TARGET].values
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=features, index=X_train.index)
    ps_train = train_df["ps_k2"].values

    n_out = (~((ps_train >= 0.1) & (ps_train <= 0.9))).sum()
    print(f"Training stays with propensity outside [0.1, 0.9]: {n_out}/{len(ps_train)} ({n_out/len(ps_train)*100:.1f}%)")

    n_neg, n_pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos = min(n_neg / max(1, n_pos) * 1.5, 10.0)

    print("\nFitting the 5 tree learners and 5-fold out-of-fold meta-features...")
    base = build_5_tree_learners(scale_pos)
    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_meta_train = np.zeros((len(y_train), len(base)))
    fitted = []
    for i, (name, est) in enumerate(base):
        oof = cross_val_predict(clone(est), X_train_s, y_train, cv=cv_splitter, method="predict_proba")[:, 1]
        X_meta_train[:, i] = oof
        cloned = clone(est)
        cloned.fit(X_train_s, y_train)
        fitted.append((name, cloned))

    def meta_features_for(df):
        X = df[features].fillna(0)
        X_s = pd.DataFrame(scaler.transform(X), columns=features, index=X.index)
        Xm = np.zeros((len(df), len(fitted)))
        for i, (name, est) in enumerate(fitted):
            Xm[:, i] = est.predict_proba(X_s)[:, 1]
        return Xm, df[TARGET].values

    Xm_val, y_val = meta_features_for(val_df)
    Xm_test, y_test = meta_features_for(test_df)
    Xm_ext, y_ext = meta_features_for(eicu_external)

    w_clip = clipped_weights(y_train, ps_train)
    w_trim, in_overlap = trimmed_weights(y_train, ps_train)

    m_clip = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)
    m_clip.fit(X_meta_train, y_train, sample_weight=w_clip)

    m_trim = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)
    m_trim.fit(X_meta_train, y_train, sample_weight=w_trim)

    results = {}
    for name, m in [("clipping_current", m_clip), ("overlap_trimming", m_trim)]:
        val_auc = roc_auc_score(y_val, m.predict_proba(Xm_val)[:, 1])
        test_auc = roc_auc_score(y_test, m.predict_proba(Xm_test)[:, 1])
        ext_auc = roc_auc_score(y_ext, m.predict_proba(Xm_ext)[:, 1])
        results[name] = {"val_auc": val_auc, "test_auc": test_auc, "ext_auc": ext_auc}
        print(f"  {name:<20}: val={val_auc:.4f}, test={test_auc:.4f}, ext={ext_auc:.4f}")

    print("\n" + "-" * 70)
    improved_val = results["overlap_trimming"]["val_auc"] > results["clipping_current"]["val_auc"]
    print(f"Validation: {'trimming better' if improved_val else 'trimming not better'}")
    print(f"Reference: earlier model (33 predictors, 5 learners) test/held-out = 0.8927/0.8069")
    print("-" * 70)

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "n_trimmed_out_of_overlap": int(n_out), "n_train": int(len(ps_train)),
            "results": results, "improved_on_validation": bool(improved_val),
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {RESULT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
