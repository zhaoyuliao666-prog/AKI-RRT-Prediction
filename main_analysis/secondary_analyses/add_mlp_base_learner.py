# Add a regularized MLP as a sixth base learner; the choice is made on the validation set
import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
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
_SCRIPTS_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fusion_train_validate import (  # noqa: E402
    load_and_prepare, fuse_and_split, leakage_safe_impute, compute_propensity_scores,
    IPWStackingClassifier, TARGET, OUTPUT_DIR, BASE_FEATURES, DERIVED_FEATURES,
)

import __main__ as _main_mod  # noqa: E402
_main_mod.IPWStackingClassifier = IPWStackingClassifier

CKPT_PATH = os.path.join(OUTPUT_DIR, "fusion_stacking.pkl")
RESULT_PATH = os.path.join(OUTPUT_DIR, "mlp_base_learner_experiment.json")


def build_5_tree_learners(scale_pos, cost_ratio=1.5):
    base = [
        ("lgb", lgb.LGBMClassifier(n_estimators=100, max_depth=5, min_child_samples=20, feature_fraction=0.7,
                                    bagging_fraction=0.8, bagging_freq=5, reg_alpha=0.1, reg_lambda=1.0,
                                    scale_pos_weight=scale_pos, random_state=42, verbose=-1, n_jobs=-1)),
        ("rf", RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=8,
                                       class_weight={0: 1, 1: cost_ratio}, random_state=42, n_jobs=-1)),
    ]
    if HAS_XGB:
        base.insert(1, ("xgb", xgb.XGBClassifier(n_estimators=100, max_depth=5, subsample=0.8, colsample_bytree=0.7,
                                                   reg_alpha=0.1, reg_lambda=1.0, min_child_weight=5,
                                                   scale_pos_weight=scale_pos, random_state=42, verbosity=0, n_jobs=-1)))
    if HAS_CATBOOST:
        base.append(("catboost", CatBoostClassifier(depth=4, iterations=200, learning_rate=0.05, l2_leaf_reg=5.0,
                                                      random_seed=42, verbose=0, auto_class_weights="Balanced",
                                                      eval_metric="AUC")))
    base.append(("extra_trees", ExtraTreesClassifier(n_estimators=200, max_depth=6, min_samples_leaf=20,
                                                       class_weight="balanced", random_state=42, n_jobs=-1)))
    return base


def build_mlp():
    # Small, strongly regularized network with early stopping (about 5000 training stays)
    return MLPClassifier(
        hidden_layer_sizes=(32, 16), activation="relu", alpha=1e-2, learning_rate_init=1e-3,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, max_iter=500,
        random_state=42,
    )


def ipw_weights(y, ps):
    p_t1 = y.mean()
    p_t0 = 1 - p_t1
    ps_clipped = np.clip(ps, 0.05, 0.95)
    w = np.where(y == 1, p_t1 / ps_clipped, p_t0 / (1 - ps_clipped))
    return np.clip(w, 0.1, 10.0) / np.clip(w, 0.1, 10.0).mean()


def main():
    print("=" * 70)
    print("Base-learner diversity: MLP as a sixth base learner")
    print("=" * 70)

    ckpt = joblib.load(CKPT_PATH)
    features = ckpt["features"]  # the 33 predictors of the main model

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

    def meta_features_for(df, fitted_base):
        X = df[features].fillna(0)
        X_s = pd.DataFrame(scaler.transform(X), columns=features, index=X.index)
        Xm = np.zeros((len(df), len(fitted_base)))
        for i, (name, est) in enumerate(fitted_base):
            Xm[:, i] = est.predict_proba(X_s)[:, 1]
        return Xm, df[TARGET].values

    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n[Baseline] five tree learners...")
    tree_base = build_5_tree_learners(scale_pos)
    X_meta_train_5 = np.zeros((len(y_train), len(tree_base)))
    fitted_5 = []
    for i, (name, est) in enumerate(tree_base):
        oof = cross_val_predict(clone(est), X_train_s, y_train, cv=cv_splitter, method="predict_proba")[:, 1]
        X_meta_train_5[:, i] = oof
        cloned = clone(est)
        cloned.fit(X_train_s, y_train)
        fitted_5.append((name, cloned))
    meta_lr_5 = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)
    meta_lr_5.fit(X_meta_train_5, y_train, sample_weight=w_train)
    Xm_val_5, y_val = meta_features_for(val_df, fitted_5)
    Xm_test_5, y_test = meta_features_for(test_df, fitted_5)
    Xm_ext_5, y_ext = meta_features_for(eicu_external, fitted_5)
    val_auc_5 = roc_auc_score(y_val, meta_lr_5.predict_proba(Xm_val_5)[:, 1])
    test_auc_5 = roc_auc_score(y_test, meta_lr_5.predict_proba(Xm_test_5)[:, 1])
    ext_auc_5 = roc_auc_score(y_ext, meta_lr_5.predict_proba(Xm_ext_5)[:, 1])
    print(f"  5 trees: val={val_auc_5:.4f}, test={test_auc_5:.4f}, ext={ext_auc_5:.4f}")

    print("\n[Experiment] adding the MLP as a sixth learner...")
    mlp_oof = cross_val_predict(build_mlp(), X_train_s, y_train, cv=cv_splitter, method="predict_proba")[:, 1]
    print(f"  MLP out-of-fold AUC (train) = {roc_auc_score(y_train, mlp_oof):.4f}")
    mlp_fitted = build_mlp()
    mlp_fitted.fit(X_train_s, y_train)

    X_meta_train_6 = np.hstack([X_meta_train_5, mlp_oof.reshape(-1, 1)])
    fitted_6 = fitted_5 + [("mlp", mlp_fitted)]
    meta_lr_6 = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)
    meta_lr_6.fit(X_meta_train_6, y_train, sample_weight=w_train)

    Xm_val_6, _ = meta_features_for(val_df, fitted_6)
    Xm_test_6, _ = meta_features_for(test_df, fitted_6)
    Xm_ext_6, _ = meta_features_for(eicu_external, fitted_6)
    val_auc_6 = roc_auc_score(y_val, meta_lr_6.predict_proba(Xm_val_6)[:, 1])
    test_auc_6 = roc_auc_score(y_test, meta_lr_6.predict_proba(Xm_test_6)[:, 1])
    ext_auc_6 = roc_auc_score(y_ext, meta_lr_6.predict_proba(Xm_ext_6)[:, 1])
    print(f"  5 trees + MLP: val={val_auc_6:.4f}, test={test_auc_6:.4f}, ext={ext_auc_6:.4f}")

    print("\n" + "-" * 70)
    improved_val = val_auc_6 > val_auc_5
    print(f"Validation: {'MLP improves' if improved_val else 'MLP does not improve'} "
          f"({val_auc_5:.4f} -> {val_auc_6:.4f})")
    print(f"Test/held-out: 5 trees={test_auc_5:.4f}/{ext_auc_5:.4f}, "
          f"5 trees + MLP={test_auc_6:.4f}/{ext_auc_6:.4f}")
    print(f"Reference: earlier model (33 predictors, 5 learners) test/held-out = 0.8927/0.8069")
    print("-" * 70)

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "tree_baseline_5": {"val_auc": val_auc_5, "test_auc": test_auc_5, "ext_auc": ext_auc_5},
            "with_mlp_6": {"val_auc": val_auc_6, "test_auc": test_auc_6, "ext_auc": ext_auc_6},
            "mlp_standalone_oof_auc_train": float(roc_auc_score(y_train, mlp_oof)),
            "improved_on_validation": bool(improved_val),
            "note": "The 5-tree baseline uses one 5-fold out-of-fold pass, as IPWStackingClassifier.fit; "
                    "values are close to, but need not equal, those of the saved model.",
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {RESULT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
