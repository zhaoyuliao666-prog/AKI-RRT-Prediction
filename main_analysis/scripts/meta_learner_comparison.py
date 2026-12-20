# Compare meta-learners for the stacking model; selection on the validation split only
import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.base import clone
from scipy.optimize import nnls
import lightgbm as lgb

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from fusion_train_validate import (  # noqa: E402
    load_and_prepare, fuse_and_split, leakage_safe_impute, compute_propensity_scores,
    build_feature_list, IPWStackingClassifier, TARGET, OUTPUT_DIR, BASE_FEATURES, DERIVED_FEATURES,
)
from sklearn.preprocessing import StandardScaler

import __main__ as _main_mod  # noqa: E402
_main_mod.IPWStackingClassifier = IPWStackingClassifier

CKPT_PATH = os.path.join(OUTPUT_DIR, "fusion_stacking.pkl")
RESULT_PATH = os.path.join(OUTPUT_DIR, "meta_learner_comparison.json")


def build_base_estimators(scale_pos):
    # Base learners with the same hyperparameters as fusion_train_validate.train_model()
    lgb_params = dict(
        n_estimators=100, max_depth=5, min_child_samples=20, feature_fraction=0.7,
        bagging_fraction=0.8, bagging_freq=5, reg_alpha=0.1, reg_lambda=1.0,
        scale_pos_weight=scale_pos, random_state=42, verbose=-1, n_jobs=-1,
    )
    base = [
        ("lgb", lgb.LGBMClassifier(**lgb_params)),
        ("rf", RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=8,
                                       class_weight={0: 1, 1: 1.5}, random_state=42, n_jobs=-1)),
    ]
    if HAS_XGB:
        base.insert(1, ("xgb", xgb.XGBClassifier(
            n_estimators=100, max_depth=5, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=0.1, reg_lambda=1.0, min_child_weight=5, scale_pos_weight=scale_pos,
            random_state=42, verbosity=0, n_jobs=-1)))
    if HAS_CATBOOST:
        base.append(("catboost", CatBoostClassifier(
            depth=4, iterations=200, learning_rate=0.05, l2_leaf_reg=5.0, random_seed=42,
            verbose=0, auto_class_weights="Balanced", eval_metric="AUC")))
    base.append(("extra_trees", ExtraTreesClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=20, class_weight="balanced",
        random_state=42, n_jobs=-1)))
    return base


def ipw_weights(y, ps):
    p_t1 = y.mean()
    p_t0 = 1 - p_t1
    ps_clipped = np.clip(ps, 0.05, 0.95)
    w = np.where(y == 1, p_t1 / ps_clipped, p_t0 / (1 - ps_clipped))
    w = np.clip(w, 0.1, 10.0)
    return w / w.mean()


def main():
    print("=" * 70)
    print("Meta-learner comparison (selection on validation only)")
    print("=" * 70)

    ckpt = joblib.load(CKPT_PATH)
    old_threshold = ckpt.get("old_threshold", 0.59)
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

    n_neg, n_pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos = min(n_neg / max(1, n_pos) * 1.5, 10.0)
    ps_train = train_df["ps_k2"].values if "ps_k2" in train_df.columns else np.full(len(y_train), 0.5)
    w_train = ipw_weights(y_train, ps_train)

    print("\nRefitting the 5 base learners and building 5-fold OOF meta-features...")
    base = build_base_estimators(scale_pos)
    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_meta_train = np.zeros((len(y_train), len(base)))
    fitted_base = []
    for i, (name, est) in enumerate(base):
        oof = cross_val_predict(clone(est), X_train_s, y_train, cv=cv_splitter, method="predict_proba")[:, 1]
        X_meta_train[:, i] = oof
        cloned = clone(est)
        cloned.fit(X_train_s, y_train)
        fitted_base.append((name, cloned))
        print(f"  {name}: OOF AUC(train) = {roc_auc_score(y_train, oof):.4f}")

    def meta_features_for(df):
        X = df[features].fillna(0)
        X_s = pd.DataFrame(scaler.transform(X), columns=features, index=X.index)
        Xm = np.zeros((len(df), len(base)))
        for i, (name, est) in enumerate(fitted_base):
            Xm[:, i] = est.predict_proba(X_s)[:, 1]
        return Xm, df[TARGET].values

    X_meta_val, y_val = meta_features_for(val_df)
    X_meta_test, y_test = meta_features_for(test_df)
    X_meta_ext, y_ext = meta_features_for(eicu_external)

    candidates = {}

    # 1. Current meta-learner
    m1 = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)
    m1.fit(X_meta_train, y_train, sample_weight=w_train)
    candidates["LR_C0.5_current_deployed"] = m1

    # 2. Grid of C
    for C in [0.05, 0.1, 0.3, 1.0, 2.0, 5.0]:
        m = LogisticRegression(C=C, max_iter=1000, class_weight="balanced", random_state=42)
        m.fit(X_meta_train, y_train, sample_weight=w_train)
        candidates[f"LR_C{C}"] = m

    # 3. Shallow LightGBM
    m_gbm = lgb.LGBMClassifier(max_depth=2, n_estimators=30, learning_rate=0.1,
                                class_weight="balanced", random_state=42, verbose=-1)
    m_gbm.fit(X_meta_train, y_train, sample_weight=w_train)
    candidates["LightGBM_shallow_meta"] = m_gbm

    # 4. Non-negative weighted average (NNLS)
    w_nnls, _ = nnls(X_meta_train, y_train.astype(float))
    w_nnls = w_nnls / max(w_nnls.sum(), 1e-9)

    def nnls_predict_proba(Xm):
        p = Xm @ w_nnls
        return np.clip(p, 1e-6, 1 - 1e-6)

    print("\n" + "-" * 70)
    print(f"{'meta-learner':<28}{'val AUC':>10}{'test AUC':>14}{'ext AUC':>10}")
    print("-" * 70)
    results = {}
    for name, m in candidates.items():
        val_auc = roc_auc_score(y_val, m.predict_proba(X_meta_val)[:, 1])
        test_auc = roc_auc_score(y_test, m.predict_proba(X_meta_test)[:, 1])
        ext_auc = roc_auc_score(y_ext, m.predict_proba(X_meta_ext)[:, 1])
        results[name] = {"val_auc": val_auc, "test_auc": test_auc, "ext_auc": ext_auc}
        print(f"{name:<28}{val_auc:>10.4f}{test_auc:>14.4f}{ext_auc:>10.4f}")

    val_auc_nnls = roc_auc_score(y_val, nnls_predict_proba(X_meta_val))
    test_auc_nnls = roc_auc_score(y_test, nnls_predict_proba(X_meta_test))
    ext_auc_nnls = roc_auc_score(y_ext, nnls_predict_proba(X_meta_ext))
    results["NNLS_weighted_blend"] = {"val_auc": val_auc_nnls, "test_auc": test_auc_nnls, "ext_auc": ext_auc_nnls}
    print(f"{'NNLS_weighted_blend':<28}{val_auc_nnls:>10.4f}{test_auc_nnls:>14.4f}{ext_auc_nnls:>10.4f}")
    print("-" * 70)

    # Select on validation AUC only, then report test and held-out AUC
    best_name = max(results, key=lambda k: results[k]["val_auc"])
    current_name = "LR_C0.5_current_deployed"
    print(f"\nSelected on validation: {best_name} (val AUC={results[best_name]['val_auc']:.4f})")
    print(f"Current: {current_name} (val AUC={results[current_name]['val_auc']:.4f})")
    print(f"\nSelected test/ext AUC: {results[best_name]['test_auc']:.4f} / {results[best_name]['ext_auc']:.4f}")
    print(f"Current test/ext AUC: {results[current_name]['test_auc']:.4f} / {results[current_name]['ext_auc']:.4f}")

    improved = (best_name != current_name) and (
        results[best_name]["test_auc"] > results[current_name]["test_auc"] and
        results[best_name]["ext_auc"] > results[current_name]["ext_auc"]
    )
    print(f"\nConclusion: {'the selected meta-learner is better on both test sets' if improved else 'no meta-learner improved on the current one (LR, C=0.5)'}")

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "results": results,
            "selected_by_validation": best_name,
            "current_deployed": current_name,
            "conclusion_improved": bool(improved),
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {RESULT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
