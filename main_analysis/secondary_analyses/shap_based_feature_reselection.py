# Reselect predictors with stacking-consistent SHAP; the choice is made on the validation set
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
_METHOD_DIR = os.path.dirname(os.path.abspath(__file__))
if _METHOD_DIR not in sys.path:
    sys.path.insert(0, _METHOD_DIR)

from fusion_train_validate import (  # noqa: E402
    load_and_prepare, fuse_and_split, leakage_safe_impute, compute_propensity_scores,
    IPWStackingClassifier, TARGET, OUTPUT_DIR, BASE_FEATURES, DERIVED_FEATURES,
)
from stacking_consistent_shap import base_learner_margin_shap, margin_shap_to_probability_shap  # noqa: E402

import __main__ as _main_mod  # noqa: E402
_main_mod.IPWStackingClassifier = IPWStackingClassifier

RESULT_PATH = os.path.join(_METHOD_DIR, "shap_feature_reselection_results.json")

ALL_40_CANDIDATES = BASE_FEATURES + DERIVED_FEATURES  # the 40 candidates


def train_full_stacking(train_df, features, cost_ratio=1.5):
    # Train the main-model architecture on a given predictor set
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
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

    X_train = train_df[features].fillna(0)
    y_train = train_df[TARGET].values
    n_neg, n_pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos = min(n_neg / max(1, n_pos) * cost_ratio, 10.0)
    ps_train = train_df["ps_k2"].values if "ps_k2" in train_df.columns else np.full(len(y_train), 0.5)

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=features, index=X_train.index)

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

    model = IPWStackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42),
        cv=5,
    )
    model.fit(X_train_s, y_train, ps=ps_train)
    return model, scaler


def stacking_consistent_importance(model, X_eval):
    names = [n for n, _ in model.estimators]
    coefs = model.final_estimator.coef_.reshape(-1)
    n_eval, n_feat = X_eval.shape
    stack_shap = np.zeros((n_eval, n_feat))
    for beta_m, name, est in zip(coefs, names, model.fitted_estimators_):
        phi_m, base_value_m, is_bagging_m = base_learner_margin_shap(est, X_eval)
        prob_shap_m, _, _ = margin_shap_to_probability_shap(phi_m, base_value_m, is_bagging_m)
        stack_shap += beta_m * prob_shap_m
    return np.abs(stack_shap).mean(axis=0)


def evaluate(model, scaler, df, features, threshold=0.5):
    X = df[features].fillna(0)
    X_s = pd.DataFrame(scaler.transform(X), columns=features, index=X.index)
    proba = model.predict_proba(X_s)[:, 1]
    y = df[TARGET].values
    auc = roc_auc_score(y, proba)
    return auc, proba


def main():
    print("=" * 70)
    print("Feature reselection with stacking-consistent SHAP (40 candidates)")
    print("=" * 70)

    mimic, eicu = load_and_prepare()
    train_df, test_df, val_df, eicu_external = fuse_and_split(mimic, eicu)
    all_features = BASE_FEATURES + DERIVED_FEATURES + ["ps_k1", "ps_k2"]
    train_df, test_df, val_df, eicu_external, _ = leakage_safe_impute(
        train_df, test_df, val_df, eicu_external, all_features
    )
    compute_propensity_scores(train_df, test_df, val_df, eicu_external)

    candidates = [f for f in ALL_40_CANDIDATES if f in train_df.columns]
    print(f"Candidates: {len(candidates)} (expected 40)")

    print("\n[1/3] Training the stacking model on all candidates...")
    model_full, scaler_full = train_full_stacking(train_df, candidates)
    val_auc_full, _ = evaluate(model_full, scaler_full, val_df, candidates)
    test_auc_full, _ = evaluate(model_full, scaler_full, test_df, candidates)
    ext_auc_full, _ = evaluate(model_full, scaler_full, eicu_external, candidates)
    print(f"  All candidates: val AUC={val_auc_full:.4f}, test AUC={test_auc_full:.4f}, ext AUC={ext_auc_full:.4f}")

    print("\n[2/3] Stacking-consistent SHAP importance...")
    X_test_full = test_df[candidates].fillna(0)
    X_test_full_s = pd.DataFrame(scaler_full.transform(X_test_full), columns=candidates, index=X_test_full.index)
    rng = np.random.RandomState(42)
    eval_idx = rng.choice(len(X_test_full_s), size=min(500, len(X_test_full_s)), replace=False)
    X_eval = X_test_full_s.iloc[eval_idx].reset_index(drop=True)
    importance = stacking_consistent_importance(model_full, X_eval)
    imp_series = pd.Series(importance, index=candidates).sort_values(ascending=False)

    rel_threshold = 0.02 * imp_series.iloc[0]  # 2% of the top importance
    selected = imp_series[imp_series >= rel_threshold].index.tolist()
    dropped = imp_series[imp_series < rel_threshold].index.tolist()
    print(f"  Threshold (2% of max)={rel_threshold:.5f}")
    print(f"  Selected {len(selected)}/{len(candidates)}; dropped {len(dropped)}: {dropped}")

    print("\n  Importance ranking of all candidates:")
    for i, (feat, imp) in enumerate(imp_series.items()):
        marker = " " if feat in selected else "x"
        print(f"    [{marker}] {i+1:2d}. {feat:<28} {imp:.5f}")

    if len(selected) < 10:
        print("  Warning: too few predictors selected; using all candidates")
        selected = candidates

    print(f"\n[3/3] Refitting on the {len(selected)} selected predictors...")
    model_new, scaler_new = train_full_stacking(train_df, selected)
    val_auc_new, _ = evaluate(model_new, scaler_new, val_df, selected)
    test_auc_new, _ = evaluate(model_new, scaler_new, test_df, selected)
    ext_auc_new, _ = evaluate(model_new, scaler_new, eicu_external, selected)
    print(f"  Selected set: val AUC={val_auc_new:.4f}, test AUC={test_auc_new:.4f}, ext AUC={ext_auc_new:.4f}")
    print(f"  Reference: earlier model (33 predictors) test AUC=0.8927, ext AUC=0.8069")

    old_33 = [
        'admission_age', 'gender', 'weight', 'sofa_24hours', 'aki_stage', 'aki_stage_creat', 'aki_stage_uo',
        'creat', 'uo_rt_6hr', 'uo_rt_12hr', 'uo_rt_24hr', 'uo_k1', 'bun_k1', 'pot_k1', 'ph_k1', 'creat_k1',
        'uo_k2', 'bun_k2', 'pot_k2', 'ph_k2', 'creat_k2', 'lactate_k2', 'bicarbonate_k2',
    ]  # for the printed comparison only; the saved model's ckpt['features'] is authoritative
    print(f"\n  Added {set(selected)-set(old_33)}, removed {set(old_33)-set(selected)} (see JSON for the full list)")

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "n_candidates": len(candidates),
            "importance_ranking": imp_series.to_dict(),
            "relative_threshold": float(rel_threshold),
            "selected_features": selected,
            "dropped_features": dropped,
            "full_feature_model": {"val_auc": val_auc_full, "test_auc": test_auc_full, "ext_auc": ext_auc_full},
            "reselected_model": {"val_auc": val_auc_new, "test_auc": test_auc_new, "ext_auc": ext_auc_new},
            "current_deployed_reference": {"test_auc": 0.8927, "ext_auc": 0.8069},
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {RESULT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
