# Baselines and ablations on the same data and split as fusion_train_validate.py
import os
import sys
import json

_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from fusion_train_validate import (
    load_and_prepare,
    fuse_and_split,
    compute_propensity_scores,
    build_feature_list,
    build_base_estimators,
    IPWStackingClassifier,
    TARGET,
    OUTPUT_DIR,
    BASE_FEATURES,
    DERIVED_FEATURES,
)
from fusion_train_validate import tune_threshold_on_val

# Unpickling fusion_stacking.pkl needs IPWStackingClassifier in __main__
import __main__ as _main_mod
_main_mod.IPWStackingClassifier = IPWStackingClassifier

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "scripts", "fusion_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# The stacking ensemble is built with fusion_train_validate.build_base_estimators,
# i.e. the same five learners and 5-fold out-of-fold set-up as the main model.

def _scale_pos_for(y_train, cost_ratio=1.5):
    # Class weight as in fusion_train_validate.train_model
    n_neg, n_pos = (y_train == 0).sum(), (y_train == 1).sum()
    return min(n_neg / max(1, n_pos) * cost_ratio, 10.0)


def _eval(model, scaler, df, features, threshold=0.5):
    X = df[features].fillna(0)
    y = df[TARGET].values
    X_s = scaler.transform(X)
    proba = model.predict_proba(X_s)[:, 1]
    pred = (proba >= threshold).astype(int)
    acc = accuracy_score(y, pred)
    try:
        auc = roc_auc_score(y, proba)
    except Exception:
        auc = 0.5
    return {"accuracy": acc, "auc": auc}


def run_baseline(name, train_df, val_df, test_df, eicu_ext, features, th_range=None):
    X_train = train_df[features].fillna(0)
    y_train = train_df[TARGET].values
    
    if 'ps_k2' in train_df.columns:
        ps_train = train_df['ps_k2'].values
    elif 'ps_k1' in train_df.columns:
        ps_train = train_df['ps_k1'].values
    else:
        ps_train = np.full(len(y_train), 0.5)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    if th_range is None:
        th_range = np.arange(0.35, 0.71, 0.02)

    if name == "LogisticRegression":
        model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    elif name == "LightGBM":
        model = lgb.LGBMClassifier(n_estimators=80, max_depth=4, class_weight="balanced", random_state=42, verbose=-1, n_jobs=-1)
    elif name == "XGBoost" and HAS_XGB:
        sw = len(y_train) / max(1, y_train.sum()) - 1
        model = xgb.XGBClassifier(n_estimators=80, max_depth=4, scale_pos_weight=sw, random_state=42, verbosity=0, n_jobs=-1)
    elif name == "RandomForest":
        model = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced", random_state=42, n_jobs=-1)
    elif name == "Stacking":
        # Same set-up as the main model: 5 learners, 5-fold OOF, overlap-trimmed weights
        model = IPWStackingClassifier(
            estimators=build_base_estimators(_scale_pos_for(y_train)),
            final_estimator=LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42),
            cv=5,
        )
    else:
        return None

    if name == "Stacking":
        model.fit(X_train_s, y_train, ps=ps_train)
    else:
        model.fit(X_train_s, y_train)
    best_t, _ = tune_threshold_on_val(model, scaler, val_df, features, thresholds=th_range)
    return {
        "name": name,
        "test_acc": _eval(model, scaler, test_df, features, best_t)["accuracy"],
        "test_auc": _eval(model, scaler, test_df, features, best_t)["auc"],
        "external_acc": _eval(model, scaler, eicu_ext, features, best_t)["accuracy"],
        "external_auc": _eval(model, scaler, eicu_ext, features, best_t)["auc"],
    }


def run_ablation(ablation_name, features_used, train_df, val_df, test_df, eicu_ext, th_range=None, use_ipw=True):
    # Ablation with the main model's set-up; use_ipw=False gives every stay weight 1
    X_train = train_df[features_used].fillna(0)
    y_train = train_df[TARGET].values
    if not use_ipw:
        ps_train = np.full(len(y_train), y_train.mean())  # weighting off (all weights 1)
    elif 'ps_k2' in train_df.columns:
        ps_train = train_df['ps_k2'].values
    elif 'ps_k1' in train_df.columns:
        ps_train = train_df['ps_k1'].values
    else:
        ps_train = np.full(len(y_train), 0.5)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    if th_range is None:
        th_range = np.arange(0.35, 0.71, 0.02)
    model = IPWStackingClassifier(
        estimators=build_base_estimators(_scale_pos_for(y_train)),
        final_estimator=LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42),
        cv=5,
    )
    model.fit(X_train_s, y_train, ps=ps_train)
    best_t, _ = tune_threshold_on_val(model, scaler, val_df, features_used, thresholds=th_range)
    return {
        "ablation": ablation_name,
        "n_features": len(features_used),
        "test_acc": _eval(model, scaler, test_df, features_used, best_t)["accuracy"],
        "test_auc": _eval(model, scaler, test_df, features_used, best_t)["auc"],
        "external_acc": _eval(model, scaler, eicu_ext, features_used, best_t)["accuracy"],
        "external_auc": _eval(model, scaler, eicu_ext, features_used, best_t)["auc"],
    }


def main():
    print("=" * 60)
    print("Baselines and ablations (same data and split)")
    print("=" * 60)
    mimic, eicu = load_and_prepare()
    train_df, test_df, val_df, eicu_external = fuse_and_split(mimic, eicu)
    compute_propensity_scores(train_df, test_df, val_df, eicu_external)
    full_features = build_feature_list(train_df)
    th_range = np.arange(0.35, 0.71, 0.02)

    # Baselines
    baselines = []
    for name in ["LogisticRegression", "LightGBM", "XGBoost", "RandomForest", "Stacking"]:
        if name == "XGBoost" and not HAS_XGB:
            continue
        print(f"  Baseline: {name} ...")
        r = run_baseline(name, train_df, val_df, test_df, eicu_external, full_features, th_range)
        if r:
            baselines.append(r)
            
    # Deep-learning baselines: read from train_deep_baselines.py (same split).
    deep_results_path = os.path.join(OUTPUT_DIR, "deep_baselines.json")
    if os.path.exists(deep_results_path):
        with open(deep_results_path, "r", encoding="utf-8") as f:
            deep_results = json.load(f)
        if "LSTM" in deep_results:
            baselines.append({
                "name": "LSTM",
                "threshold": 0.5,
                "test_auc": deep_results["LSTM"]["test"]["auc"],
                "external_auc": deep_results["LSTM"]["external"]["auc"],
                "source": "train_deep_baselines.py",
            })
        if "DuETT_style_transformer" in deep_results:
            baselines.append({
                "name": "DuETT_style_transformer",
                "threshold": 0.5,
                "test_auc": deep_results["DuETT_style_transformer"]["test"]["auc"],
                "external_auc": deep_results["DuETT_style_transformer"]["external"]["auc"],
                "source": "train_deep_baselines.py (simplified DuETT-style re-implementation)",
            })
    else:
        print(f"  Warning: {deep_results_path} not found; skipping LSTM/DuETT baselines. "
      f"Run: python scripts/train_deep_baselines.py")

    # Ablations
    ablations = []
    # Full model
    print("  Ablation: Full ...")
    ablations.append(run_ablation("Full", full_features, train_df, val_df, test_df, eicu_external, th_range))

    # Without weighting
    print("  Ablation: w/o PS ...")
    ablations.append(run_ablation("w/o PS", full_features, train_df, val_df, test_df, eicu_external,
                                   th_range, use_ipw=False))

    # Without lactate and bicarbonate (and lactate_elevated)
    no_lac_bic = [f for f in full_features if f not in ("lactate_k2", "bicarbonate_k2", "lactate_elevated_k2")]
    if no_lac_bic != full_features:
        print("  Ablation: w/o Lactate&Bicarbonate ...")
        ablations.append(run_ablation("w/o Lactate&Bicarbonate", no_lac_bic, train_df, val_df, test_df, eicu_external, th_range))

    # Without derived predictors
    base_ps = [f for f in full_features if f in BASE_FEATURES or f in ("ps_k1", "ps_k2")]
    print("  Ablation: w/o Derived ...")
    ablations.append(run_ablation("w/o Derived", base_ps, train_df, val_df, test_df, eicu_external, th_range))

    out = {
        "baselines": baselines,
        "ablations": ablations,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "n_val": len(val_df),
        "n_external": len(eicu_external),
    }
    path = os.path.join(OUTPUT_DIR, "baseline_ablation.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
