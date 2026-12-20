# Bootstrap 95% CIs for the four baselines of Table 2
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

_SCRIPTS_DIR = next(str(q / "scripts") for q in __import__("pathlib").Path(__file__).resolve().parents if (q / "scripts" / "fusion_train_validate.py").is_file())
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fusion_train_validate import (  # noqa: E402
    load_and_prepare, fuse_and_split, leakage_safe_impute, compute_propensity_scores,
    build_feature_list, TARGET, BASE_FEATURES, DERIVED_FEATURES,
)

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

RESULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_ci_results.json")


def bootstrap_auc_ci(y_true, y_prob, n_boot=2000, seed=42, alpha=0.05):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))
    return float(np.percentile(aucs, 100 * alpha / 2)), float(np.percentile(aucs, 100 * (1 - alpha / 2)))


def main():
    print("=" * 70)
    print("Bootstrap 95% CIs for the baselines (Table 2)")
    print("=" * 70)

    mimic, eicu = load_and_prepare()
    train_df, test_df, val_df, eicu_external = fuse_and_split(mimic, eicu)
    all_features = BASE_FEATURES + DERIVED_FEATURES + ["ps_k1", "ps_k2"]
    train_df, test_df, val_df, eicu_external, _ = leakage_safe_impute(
        train_df, test_df, val_df, eicu_external, all_features
    )
    compute_propensity_scores(train_df, test_df, val_df, eicu_external)
    features = build_feature_list(train_df)

    X_train = train_df[features].fillna(0)
    y_train = train_df[TARGET].values
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(test_df[features].fillna(0))
    X_ext_s = scaler.transform(eicu_external[features].fillna(0))
    y_test = test_df[TARGET].values
    y_ext = eicu_external[TARGET].values

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "LightGBM": lgb.LGBMClassifier(n_estimators=80, max_depth=4, class_weight="balanced",
                                        random_state=42, verbose=-1, n_jobs=-1),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced",
                                                random_state=42, n_jobs=-1),
    }
    if HAS_XGB:
        sw = len(y_train) / max(1, y_train.sum()) - 1
        models["XGBoost"] = xgb.XGBClassifier(n_estimators=80, max_depth=4, scale_pos_weight=sw,
                                               random_state=42, verbosity=0, n_jobs=-1)

    results = {}
    global PRED, Y_TEST, Y_EXT
    PRED = {}
    Y_TEST, Y_EXT = y_test, y_ext
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        p_test = model.predict_proba(X_test_s)[:, 1]
        p_ext = model.predict_proba(X_ext_s)[:, 1]
        test_auc = roc_auc_score(y_test, p_test)
        ext_auc = roc_auc_score(y_ext, p_ext)
        test_lo, test_hi = bootstrap_auc_ci(y_test, p_test)
        ext_lo, ext_hi = bootstrap_auc_ci(y_ext, p_ext)
        results[name] = {
            "test_auc": test_auc, "test_ci": [test_lo, test_hi],
            "ext_auc": ext_auc, "ext_ci": [ext_lo, ext_hi],
        }
        PRED[name] = (p_test, p_ext)
        print(f"  {name:<20} test={test_auc:.4f} ({test_lo:.4f}-{test_hi:.4f})  "
              f"ext={ext_auc:.4f} ({ext_lo:.4f}-{ext_hi:.4f})")

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {RESULT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
    import numpy as _np
    _np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_predictions_local_only.npz"), y_test=Y_TEST, y_ext=Y_EXT, **{k + "_test": v[0] for k, v in PRED.items()}, **{k + "_ext": v[1] for k, v in PRED.items()})
