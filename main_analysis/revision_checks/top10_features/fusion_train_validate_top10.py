# Main analysis: weighted stacking for RRT within 24 h of KDIGO stage 3 (MIMIC-IV + eICU-CRD)

import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold, GroupShuffleSplit
from sklearn.base import clone
import lightgbm as lgb

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# CatBoost (optional; a LightGBM variant is used if it is not installed)
try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
    print("CatBoost not available, will use LightGBM variant as fallback")

from sklearn.metrics import recall_score, precision_score, f1_score, roc_curve, precision_recall_curve
from sklearn.isotonic import IsotonicRegression


# ============================================================================
# Threshold search on the validation split
# ============================================================================
def find_optimal_thresholds(y_true, y_prob, method='all'):
    # Search decision thresholds on the validation split
    results = {}
    
    # A: maximise Youden's index (sensitivity + specificity - 1)
    fpr, tpr, thresholds_roc = roc_curve(y_true, y_prob)
    youden_idx = tpr - fpr
    # Skip the extreme thresholds
    valid_mask = (thresholds_roc > 0.01) & (thresholds_roc < 0.99)
    if valid_mask.sum() > 0:
        valid_indices = np.where(valid_mask)[0]
        best_youden_local = np.argmax(youden_idx[valid_mask])
        best_youden_idx = valid_indices[best_youden_local]
    else:
        best_youden_idx = np.argmax(youden_idx)
    
    results['youden'] = {
        'threshold': float(thresholds_roc[best_youden_idx]),
        'sensitivity': float(tpr[best_youden_idx]),
        'specificity': float(1 - fpr[best_youden_idx]),
        'youden_index': float(youden_idx[best_youden_idx])
    }
    
    # B: maximise F1
    thresholds = np.arange(0.05, 0.95, 0.01)
    f1s = []
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        if preds.sum() > 0 and (1 - preds).sum() > 0:
            f1s.append(f1_score(y_true, preds))
        else:
            f1s.append(0)
    f1s = np.array(f1s)
    best_f1_idx = np.argmax(f1s)
    
    # Sensitivity and specificity at the F1 optimum
    f1_preds = (y_prob >= thresholds[best_f1_idx]).astype(int)
    f1_sens = recall_score(y_true, f1_preds)
    f1_spec = (f1_preds[y_true == 0] == 0).mean() if (y_true == 0).sum() > 0 else 0
    
    results['f1'] = {
        'threshold': float(thresholds[best_f1_idx]),
        'f1': float(f1s[best_f1_idx]),
        'sensitivity': float(f1_sens),
        'specificity': float(f1_spec)
    }
    
    # C: sensitivity >= 0.60, maximise specificity
    results['clinical_60'] = None
    for t in np.arange(0.95, 0.04, -0.01):  # from high to low
        preds = (y_prob >= t).astype(int)
        if preds.sum() == 0:
            continue
        sens = recall_score(y_true, preds)
        spec = (preds[y_true == 0] == 0).mean() if (y_true == 0).sum() > 0 else 0
        if sens >= 0.60:
            results['clinical_60'] = {
                'threshold': float(t),
                'sensitivity': float(sens),
                'specificity': float(spec)
            }
            break
    
    # D: sensitivity >= 0.70
    results['clinical_70'] = None
    for t in np.arange(0.95, 0.04, -0.01):
        preds = (y_prob >= t).astype(int)
        if preds.sum() == 0:
            continue
        sens = recall_score(y_true, preds)
        spec = (preds[y_true == 0] == 0).mean() if (y_true == 0).sum() > 0 else 0
        if sens >= 0.70:
            results['clinical_70'] = {
                'threshold': float(t),
                'sensitivity': float(sens),
                'specificity': float(spec)
            }
            break
    
    # E: sensitivity >= 0.80
    results['clinical_80'] = None
    for t in np.arange(0.95, 0.04, -0.01):
        preds = (y_prob >= t).astype(int)
        if preds.sum() == 0:
            continue
        sens = recall_score(y_true, preds)
        spec = (preds[y_true == 0] == 0).mean() if (y_true == 0).sum() > 0 else 0
        if sens >= 0.80:
            results['clinical_80'] = {
                'threshold': float(t),
                'sensitivity': float(sens),
                'specificity': float(spec)
            }
            break
    
    # Fixed threshold 0.59 (used for the reported results)
    old_preds = (y_prob >= 0.59).astype(int)
    old_sens = recall_score(y_true, old_preds) if old_preds.sum() > 0 else 0
    old_spec = (old_preds[y_true == 0] == 0).mean() if (y_true == 0).sum() > 0 else 0
    results['old_0.59'] = {
        'threshold': 0.59,
        'sensitivity': float(old_sens),
        'specificity': float(old_spec)
    }
    
    # Accuracy-optimal threshold
    best_acc_threshold = 0.5
    best_acc = 0
    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        acc = accuracy_score(y_true, y_pred_t)
        if acc > best_acc:
            best_acc = acc
            best_acc_threshold = t
    
    acc_opt_preds = (y_prob >= best_acc_threshold).astype(int)
    acc_opt_sens = recall_score(y_true, acc_opt_preds, zero_division=0)
    acc_opt_spec = (acc_opt_preds[y_true == 0] == 0).mean() if (y_true == 0).sum() > 0 else 0
    results['accuracy_opt'] = {
        'threshold': float(best_acc_threshold),
        'sensitivity': float(acc_opt_sens),
        'specificity': float(acc_opt_spec),
        'accuracy': float(best_acc),
        'name': 'Accuracy-optimal',
    }
    
    # Balanced threshold (harmonic mean of accuracy and sensitivity)
    best_balanced_threshold = 0.5
    best_balanced_score = 0
    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        acc = accuracy_score(y_true, y_pred_t)
        sens = recall_score(y_true, y_pred_t, zero_division=0)
        # Harmonic mean
        if acc + sens > 0:
            balanced = 2 * acc * sens / (acc + sens)
        else:
            balanced = 0
        if balanced > best_balanced_score:
            best_balanced_score = balanced
            best_balanced_threshold = t
    
    balanced_preds = (y_prob >= best_balanced_threshold).astype(int)
    balanced_sens = recall_score(y_true, balanced_preds, zero_division=0)
    balanced_spec = (balanced_preds[y_true == 0] == 0).mean() if (y_true == 0).sum() > 0 else 0
    balanced_acc = accuracy_score(y_true, balanced_preds)
    results['balanced'] = {
        'threshold': float(best_balanced_threshold),
        'sensitivity': float(balanced_sens),
        'specificity': float(balanced_spec),
        'accuracy': float(balanced_acc),
        'balanced_score': float(best_balanced_score),
        'name': 'Balanced (accuracy-sensitivity)',
    }
    
    return results


# ============================================================================
# Focal loss for LightGBM (optional; not used for the reported results)
# ============================================================================
def focal_loss_lgb(y_pred, dtrain, gamma=2.0, alpha=0.75):
    # Focal loss for LightGBM (not used for the reported results)
    y_true = dtrain.get_label()
    p = 1.0 / (1.0 + np.exp(-y_pred))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    
    # Focal Loss gradient
    grad = alpha * (1 - p)**gamma * (gamma * p * np.log(p) + p - 1) * y_true \
         + (1 - alpha) * p**gamma * (-gamma * (1 - p) * np.log(1 - p) + p) * (1 - y_true)
    
    # Approximate Hessian
    hess = np.abs(grad) * (1 - np.abs(grad)) + 1e-6
    
    return grad, hess


def focal_loss_eval(y_pred, dtrain, gamma=2.0, alpha=0.75):
    # Focal loss evaluation metric
    y_true = dtrain.get_label()
    p = 1.0 / (1.0 + np.exp(-y_pred))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    
    loss = -alpha * y_true * (1 - p)**gamma * np.log(p) \
           - (1 - alpha) * (1 - y_true) * p**gamma * np.log(1 - p)
    
    return 'focal_loss', np.mean(loss), False


# ============================================================================
# Isotonic recalibration
# ============================================================================
def calibrate_predictions(y_val, prob_val, prob_test, prob_ext=None):
    # Fit an isotonic calibrator on the validation split and apply it to the other sets
    print("\n  Isotonic recalibration...")
    
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(prob_val, y_val)
    
    prob_val_cal = iso.predict(prob_val)
    prob_test_cal = iso.predict(prob_test)
    prob_ext_cal = iso.predict(prob_ext) if prob_ext is not None else None
    
    # Mean predicted probability before and after recalibration
    print(f"    Validation: raw mean {prob_val.mean():.4f} -> calibrated {prob_val_cal.mean():.4f}")
    print(f"    Test: raw mean {prob_test.mean():.4f} -> calibrated {prob_test_cal.mean():.4f}")
    if prob_ext is not None:
        print(f"    External: raw mean {prob_ext.mean():.4f} -> calibrated {prob_ext_cal.mean():.4f}")
    
    return prob_val_cal, prob_test_cal, prob_ext_cal, iso


# ============================================================================
# Optuna hyperparameter search (optional; disabled for the reported results)
# ============================================================================
def optuna_hyperparameter_search(X_train, y_train, n_trials=50):
    # Optuna search for LightGBM parameters (disabled for the reported results)
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("Optuna not installed. Run: pip install optuna")
        return None
    
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from lightgbm import LGBMClassifier
    
    def objective(trial):
        params = {
            'max_depth': trial.suggest_int('max_depth', 3, 8),
            'n_estimators': trial.suggest_int('n_estimators', 80, 400),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 10, 50),
            'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        }
        
        model = LGBMClassifier(**params, class_weight='balanced', verbose=-1, random_state=42)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        # Average precision as the objective
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='average_precision')
        return scores.mean()
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    print(f"\n=== Optuna best parameters ===")
    print(f"Best AP (Average Precision): {study.best_value:.4f}")
    for k, v in study.best_params.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.6f}")
        else:
            print(f"  {k}: {v}")
    
    return study.best_params


# ============================================================================
# SHAP-based feature selection (training split only)
# ============================================================================
def shap_feature_selection(X_train, y_train, feature_names, min_importance=0.001):
    # Select features by mean |SHAP| of a LightGBM model on the training split
    try:
        import shap
    except ImportError:
        print("SHAP not installed. Run: pip install shap")
        print("Skipping feature selection, returning all features")
        return list(range(len(feature_names))), list(feature_names)
    
    from lightgbm import LGBMClassifier
    
    print("\n=== SHAP-based feature selection ===")
    
    # LightGBM model for importance
    quick_model = LGBMClassifier(
        max_depth=4, 
        n_estimators=100, 
        learning_rate=0.05,
        class_weight='balanced', 
        verbose=-1, 
        random_state=42
    )
    quick_model.fit(X_train, y_train)
    
    # SHAP values
    explainer = shap.TreeExplainer(quick_model)
    shap_values = explainer.shap_values(X_train)
    
    # Binary classifiers may return [negative class, positive class]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # positive class
    
    # Mean absolute SHAP value
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    
    # Sort by importance
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': mean_abs_shap
    }).sort_values('mean_abs_shap', ascending=False)
    
    print("\n  SHAP importance ranking:")
    print("  " + "-" * 45)
    for idx, row in importance_df.iterrows():
        marker = "  " if row['mean_abs_shap'] >= min_importance else "x "
        print(f"  {marker}{row['feature']:<25} {row['mean_abs_shap']:.4f}")
    print("  " + "-" * 45)
    
    # Keep features with mean |SHAP| > min_importance
    selected = importance_df[importance_df['mean_abs_shap'] >= min_importance]['feature'].tolist()
    selected_idx = [i for i, name in enumerate(feature_names) if name in selected]
    
    print(f"\n  Selected {len(selected)}/{len(feature_names)} features (cut-off={min_importance})")
    print(f"  Dropped: {[f for f in feature_names if f not in selected]}")
    
    return selected_idx, selected


# Paths
# project root: the first parent folder that contains scripts/fusion_train_validate.py
PROJECT_ROOT = next(str(q) for q in __import__("pathlib").Path(__file__).resolve().parents if (q / "scripts" / "fusion_train_validate.py").is_file())
MIMIC_PATH = os.path.join(PROJECT_ROOT, "data", "mimic_preprocessed.csv")
EICU_PATH = os.path.join(PROJECT_ROOT, "data", "eicu_preprocessed.csv")
# own output folder, so scripts/fusion_results is not touched
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_a1")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# k1 (at or before T0) and k2 (0-24 h after T0) predictors
BASE_FEATURES = [
    'admission_age', 'gender', 'weight', 'sofa_24hours',
    'aki_stage', 'aki_stage_creat', 'aki_stage_uo', 'creat',
    'uo_rt_6hr', 'uo_rt_12hr', 'uo_rt_24hr',
    'uo_k1', 'bun_k1', 'pot_k1', 'ph_k1', 'creat_k1',
    'uo_k2', 'bun_k2', 'pot_k2', 'ph_k2', 'creat_k2',
    'lactate_k2', 'bicarbonate_k2',
]
# Derived predictors (fixed transformations, no fitting)
DERIVED_FEATURES = [
    'bun_creat_ratio_k1', 'bun_creat_ratio_k2', 'ph_change', 'uo_change',
    'acidosis_k2', 'hyperk_k2',
    'lactate_elevated_k2',  # lactate > 2 mmol/L
    'egfr_k1', 'egfr_k2', 'egfr_decline_k2',
    'oliguria_k2', 'anuria_k2', 'complication_score_k2',
    # Interaction terms
    'creat_uo_interaction', 'sofa_creat_interaction', 
    'acidosis_severity', 'renal_deterioration',
]
# Auxiliary (propensity) models
PS_FEATURES_K1 = ['bun_k1', 'ph_k1', 'pot_k1']
PS_FEATURES_K2 = ['bun_k2', 'ph_k2', 'pot_k2', 'uo_k2', 'lactate_k2', 'bicarbonate_k2']

# Outcome: a1 = RRT started within 24 h of T0
TARGET = 'a1'


def _calc_egfr(creat, age, gender_val):
    # CKD-EPI equation; gender_val: 1 = male, 0 = female
    if pd.isna(creat) or pd.isna(age) or creat <= 0:
        return np.nan
    creat = max(creat, 0.1)
    age = min(max(age, 1), 120)
    if gender_val == 1:
        k, a = (0.9, -0.411) if creat <= 0.9 else (0.9, -1.209)
    else:
        k, a = (0.7, -0.329) if creat <= 0.7 else (0.7, -1.209)
    return 141 * (creat / k) ** a * (0.993 ** age) * (1.012 if gender_val == 0 else 1)


# Columns removed before modelling (they encode the outcome)
LEAKAGE_COLUMNS = [
    'aki_to_rrt_hours',   # time to RRT
    'aki_to_death_days',  # time to death
    'rrt_flag',           # outcome
    'received_rrt',       # outcome
    'rrt_onset_time',     # time of RRT
]


def remove_leakage_columns(df, source_name=''):
    # Drop columns that encode the outcome
    dropped = []
    for col in LEAKAGE_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=[col])
            dropped.append(col)
    if dropped:
        print(f"  [{source_name}] dropped: {dropped}")
    return df


def add_derived_features(df):
    # Derived predictors: fixed transformations, no fitting
    d = df.copy()
    g = d.get('gender', pd.Series(0, index=d.index))
    if hasattr(g, 'map') and g.dtype == object:
        g = g.map({'M': 1, 'Male': 1, 'F': 0, 'Female': 0}).fillna(0)
    g = pd.to_numeric(g, errors='coerce').fillna(0).astype(int)

    if 'bun_k1' in d.columns and 'creat_k1' in d.columns:
        d['bun_creat_ratio_k1'] = (d['bun_k1'].fillna(0) + 1) / (d['creat_k1'].fillna(0) + 1)
    if 'bun_k2' in d.columns and 'creat_k2' in d.columns:
        d['bun_creat_ratio_k2'] = (d['bun_k2'].fillna(0) + 1) / (d['creat_k2'].fillna(0) + 1)
    if 'ph_k1' in d.columns and 'ph_k2' in d.columns:
        d['ph_change'] = np.abs(d['ph_k2'].fillna(0) - d['ph_k1'].fillna(0))
    if 'uo_k1' in d.columns and 'uo_k2' in d.columns:
        d['uo_change'] = d['uo_k2'].fillna(0) - d['uo_k1'].fillna(0)
    if 'ph_k2' in d.columns:
        d['acidosis_k2'] = (d['ph_k2'].fillna(7.4) < 7.2).astype(float)
    if 'pot_k2' in d.columns:
        d['hyperk_k2'] = (d['pot_k2'].fillna(4) > 5.5).astype(float)
    if 'lactate_k2' in d.columns:
        d['lactate_elevated_k2'] = (d['lactate_k2'].fillna(1) > 2.0).astype(float)

    # eGFR
    age_arr = d['admission_age'].fillna(65).values if 'admission_age' in d.columns else np.full(len(d), 65)
    for col, out in [('creat_k1', 'egfr_k1'), ('creat_k2', 'egfr_k2')]:
        if col in d.columns:
            d[out] = [_calc_egfr(float(x) if not pd.isna(x) else 2, float(age_arr[i]), int(g.iloc[i]) if i < len(g) else 0) for i, x in enumerate(d[col])]
    if 'egfr_k1' in d.columns and 'egfr_k2' in d.columns:
        d['egfr_decline_k2'] = d['egfr_k1'].fillna(100) - d['egfr_k2'].fillna(100)

    # oliguria (<0.5 mL/kg/h), anuria (<0.05)
    if 'uo_k2' in d.columns:
        u = d['uo_k2'].fillna(10)
        d['oliguria_k2'] = (u < 0.5).astype(float)
        d['anuria_k2'] = (u < 0.05).astype(float)
    a2 = d.get('acidosis_k2', pd.Series(0, index=d.index))
    h2 = d.get('hyperk_k2', pd.Series(0, index=d.index))
    o2 = d.get('oliguria_k2', pd.Series(0, index=d.index))
    d['complication_score_k2'] = a2.fillna(0) + h2.fillna(0) + o2.fillna(0)
    
    # Interaction terms
    # Creatinine x urine output
    if 'creat_k2' in d.columns and 'uo_k2' in d.columns:
        d['creat_uo_interaction'] = d['creat_k2'] * (1 / (d['uo_k2'] + 0.01))
    
    # SOFA x creatinine
    if 'sofa_24hours' in d.columns and 'creat_k2' in d.columns:
        d['sofa_creat_interaction'] = d['sofa_24hours'] * d['creat_k2']
    
    # Acidosis severity (pH and bicarbonate)
    if 'ph_k2' in d.columns and 'bicarbonate_k2' in d.columns:
        d['acidosis_severity'] = (7.4 - d['ph_k2'].fillna(7.35)) * (24 - d['bicarbonate_k2'].fillna(22))
    
    # Rate of eGFR decline
    if 'egfr_decline_k2' in d.columns and 'creat_k2' in d.columns:
        d['renal_deterioration'] = d['egfr_decline_k2'] * d['creat_k2']
    
    return d


def build_feature_list(train_df):
    # Feature list from the columns present in the training data
    # Remove 'ps_k1', 'ps_k2' from the features used by tree models to prevent feature masking/shortcuts
    feats = BASE_FEATURES.copy()
    for x in DERIVED_FEATURES:
        if x in train_df.columns:
            feats.append(x)
    return feats


def align_columns(df, source='mimic'):
    # Harmonise column names and formats
    df = df.copy()
    # Patient ID
    id_col = 'icustay_id' if 'icustay_id' in df.columns else 'patientunitstayid'
    df['patient_id'] = df[id_col].astype(str) + f'_{source}'

    # Sex
    if 'gender' in df.columns:
        if df['gender'].dtype == object or df['gender'].dtype.name == 'object':
            df['gender'] = df['gender'].map({'M': 1, 'Male': 1, 'F': 0, 'Female': 0}).fillna(0)
        df['gender'] = pd.to_numeric(df['gender'], errors='coerce').fillna(0)

    # Outcome a1: RRT within 24 h of T0
    if 'a1' in df.columns:
        df['a1'] = pd.to_numeric(df['a1'], errors='coerce').fillna(0).astype(int)
    elif 'received_rrt' in df.columns:
        # Use received_rrt only if a1 is missing
        df['a1'] = df['received_rrt'].astype(int)
    else:
        df['a1'] = 0

    # Fill missing predictors (zero, constants, or carry forward k1 -> k2 -> k3)
    base_ps = BASE_FEATURES + ['ps_k1', 'ps_k2']
    for col in base_ps:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Missing k2 bun/pot/ph: carry forward k1
    for base in ['bun', 'pot', 'ph']:
        c, c1 = f'{base}_k2', f'{base}_k1'
        if c in df.columns and c1 in df.columns:
            df[c] = df[c].fillna(df[c1])
    # lactate/bicarbonate: carry forward k1, otherwise a typical normal value
    if 'lactate_k2' in df.columns:
        if 'lactate_k1' in df.columns:
            df['lactate_k2'] = df['lactate_k2'].fillna(df['lactate_k1'])
        df['lactate_k2'] = df['lactate_k2'].fillna(2.0)
    if 'bicarbonate_k2' in df.columns:
        if 'bicarbonate_k1' in df.columns:
            df['bicarbonate_k2'] = df['bicarbonate_k2'].fillna(df['bicarbonate_k1'])
        df['bicarbonate_k2'] = df['bicarbonate_k2'].fillna(22.0)

    for c in BASE_FEATURES:
        if c in df.columns:
            df[c] = df[c].fillna(0)
    # Clip to plausible ranges
    for c in ['uo_k1', 'uo_k2', 'uo_rt_6hr', 'uo_rt_12hr', 'uo_rt_24hr']:
        if c in df.columns:
            df[c] = df[c].clip(0, 10)
    if 'sofa_24hours' in df.columns:
        df['sofa_24hours'] = df['sofa_24hours'].clip(0, 24)

    return df


def load_and_prepare():
    # Load and harmonise the MIMIC-IV and eICU-CRD data
    print("=" * 60)
    print("1. Loading data")
    print("=" * 60)

    if not os.path.exists(MIMIC_PATH):
        raise FileNotFoundError(f"MIMIC-IV data not found: {MIMIC_PATH}\nRun 1_mimic_preprocessing first")
    if not os.path.exists(EICU_PATH):
        raise FileNotFoundError(f"eICU-CRD data not found: {EICU_PATH}\nRun 2_eicu_preprocessing first")

    mimic = pd.read_csv(MIMIC_PATH)
    eicu = pd.read_csv(EICU_PATH)

    # eICU: one row per stay
    eicu = eicu.drop_duplicates(subset=['patientunitstayid'], keep='first').reset_index(drop=True)

    print(f"  MIMIC: {len(mimic)}")
    print(f"  eICU:  {len(eicu)}")

    mimic = align_columns(mimic, 'mimic')
    eicu = align_columns(eicu, 'eicu')
    
    # Drop outcome-encoding columns before deriving predictors
    print("\n  Dropping outcome-encoding columns...")
    mimic = remove_leakage_columns(mimic, 'MIMIC')
    eicu = remove_leakage_columns(eicu, 'eICU')
    
    mimic = add_derived_features(mimic)
    eicu = add_derived_features(eicu)

    return mimic, eicu


def fuse_and_split(mimic, eicu, seed=123):
    # Half of eICU joins MIMIC-IV for development (split 7:2:1); the other half is held out
    print("\n" + "=" * 60)
    print("2. Fusion and split (by patient)")
    print("=" * 60)

    np.random.seed(seed)

    # Patient IDs
    # MIMIC-IV: subject_id (a patient may have several admissions)
    if 'subject_id' in mimic.columns:
        mimic_patient_col = 'subject_id'
    elif 'subject_id.x' in mimic.columns:
        mimic_patient_col = 'subject_id.x'
    else:
        mimic_patient_col = None
        print("  Warning: subject_id not found in MIMIC-IV; splitting by stay")
    
    # eICU-CRD: patienthealthsystemstayid
    if 'patienthealthsystemstayid' in eicu.columns:
        eicu_patient_col = 'patienthealthsystemstayid'
    else:
        eicu_patient_col = None
        print("  Warning: patienthealthsystemstayid not found in eICU-CRD; splitting by stay")

    # eICU-CRD: 50/50 split by patient
    if eicu_patient_col:
        # Unique patients
        unique_patients = eicu[eicu_patient_col].unique()
        np.random.shuffle(unique_patients)
        n_half = len(unique_patients) // 2
        fuse_patients = set(unique_patients[:n_half])
        external_patients = set(unique_patients[n_half:])
        
        eicu_fuse = eicu[eicu[eicu_patient_col].isin(fuse_patients)].copy()
        eicu_external = eicu[eicu[eicu_patient_col].isin(external_patients)].copy()
        print(f"  eICU split by patient ({len(fuse_patients)} + {len(external_patients)} patients)")
    else:
        # Fall back to a split by stay
        n_eicu = len(eicu)
        idx = np.random.permutation(n_eicu)
        n_half = n_eicu // 2
        eicu_fuse = eicu.iloc[idx[:n_half]].copy()
        eicu_external = eicu.iloc[idx[n_half:]].copy()

    print(f"  eICU development part: {len(eicu_fuse)}")
    print(f"  eICU held-out part: {len(eicu_external)}")

    # Common patient ID column
    mimic_copy = mimic.copy()
    eicu_fuse_copy = eicu_fuse.copy()
    
    # Patient ID used for splitting
    if mimic_patient_col:
        mimic_copy['_patient_group'] = mimic_copy[mimic_patient_col].astype(str) + '_mimic'
    else:
        mimic_copy['_patient_group'] = mimic_copy['patient_id']
    
    if eicu_patient_col:
        eicu_fuse_copy['_patient_group'] = eicu_fuse_copy[eicu_patient_col].astype(str) + '_eicu'
    else:
        eicu_fuse_copy['_patient_group'] = eicu_fuse_copy['patient_id']

    # Fuse
    common_cols = [c for c in mimic_copy.columns if c in eicu_fuse_copy.columns]
    if '_patient_group' not in common_cols:
        common_cols.append('_patient_group')
    
    fused = pd.concat([
        mimic_copy[common_cols],
        eicu_fuse_copy[common_cols]
    ], ignore_index=True)

    fused['dataset'] = ['MIMIC'] * len(mimic) + ['eICU'] * len(eicu_fuse)
    print(f"  Fused: {len(fused)} (MIMIC {len(mimic)} + eICU {len(eicu_fuse)})")

    # GroupShuffleSplit keeps all stays of a patient in one set
    groups = fused['_patient_group'].values
    y = fused[TARGET].values if TARGET in fused.columns else np.zeros(len(fused))
    
    # First split: 70% train, 30% rest
    gss1 = GroupShuffleSplit(n_splits=1, train_size=0.7, random_state=seed)
    train_idx, temp_idx = next(gss1.split(fused, y, groups))
    
    # Second split: rest -> 2/3 test, 1/3 validation (20% and 10% overall)
    temp_groups = groups[temp_idx]
    temp_y = y[temp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, train_size=0.667, random_state=seed)  # 2/3 of 30% = 20%
    test_local_idx, val_local_idx = next(gss2.split(np.zeros(len(temp_idx)), temp_y, temp_groups))
    
    test_idx = temp_idx[test_local_idx]
    val_idx = temp_idx[val_local_idx]

    train_df = fused.iloc[train_idx].reset_index(drop=True)
    test_df = fused.iloc[test_idx].reset_index(drop=True)
    val_df = fused.iloc[val_idx].reset_index(drop=True)
    
    # Drop helper columns
    for df in [train_df, test_df, val_df]:
        if '_patient_group' in df.columns:
            df.drop('_patient_group', axis=1, inplace=True)

    # Check that no patient is in two sets
    train_patients = set(fused.iloc[train_idx]['_patient_group'])
    test_patients = set(fused.iloc[test_idx]['_patient_group'])
    val_patients = set(fused.iloc[val_idx]['_patient_group'])
    
    overlap_train_test = len(train_patients & test_patients)
    overlap_train_val = len(train_patients & val_patients)
    overlap_test_val = len(test_patients & val_patients)
    
    print(f"\n  Patient overlap check")
    print(f"    Train: {len(train_df)} ({len(train_patients)} patients)")
    print(f"    Test: {len(test_df)} ({len(test_patients)} patients)")
    print(f"    Validation: {len(val_df)} ({len(val_patients)} patients)")
    print(f"    Overlap: train-test={overlap_train_test}, train-val={overlap_train_val}, test-val={overlap_test_val}")
    
    if overlap_train_test > 0 or overlap_train_val > 0 or overlap_test_val > 0:
        print("    Warning: patients overlap between sets")
    else:
        print("    OK: no patient overlap")

    return train_df, test_df, val_df, eicu_external


def leakage_safe_impute(train_df, test_df, val_df, external_df, feature_cols):
    # Median imputation fitted on the training split only
    print("\n  Median imputation (training split)...")
    
    # Numeric predictors only (ps_k1 and ps_k2 are added later)
    numeric_features = [c for c in feature_cols if c in train_df.columns 
                        and c not in ['ps_k1', 'ps_k2']
                        and train_df[c].dtype in ['float64', 'float32', 'int64', 'int32']]
    
    if not numeric_features:
        print("    No numeric predictors to impute")
        return train_df, test_df, val_df, external_df, None
    
    # Columns with missing values in the training split
    train_missing = train_df[numeric_features].isnull().sum()
    train_not_all_missing = [c for c in numeric_features if train_df[c].notna().sum() > 0]
    cols_with_missing = [c for c in train_not_all_missing if train_missing[c] > 0]
    
    if not cols_with_missing:
        print("    No missing values")
        return train_df, test_df, val_df, external_df, None
    
    print(f"    Imputing {len(cols_with_missing)} columns")
    
    # Fit on the training split
    imputer = SimpleImputer(strategy='median')
    train_imputed = train_df.copy()
    train_imputed[cols_with_missing] = imputer.fit_transform(train_df[cols_with_missing])
    
    # Apply to the other sets
    test_imputed = test_df.copy()
    test_imputed[cols_with_missing] = imputer.transform(test_df[cols_with_missing])
    
    val_imputed = val_df.copy()
    val_imputed[cols_with_missing] = imputer.transform(val_df[cols_with_missing])
    
    external_imputed = external_df.copy()
    external_imputed[cols_with_missing] = imputer.transform(external_df[cols_with_missing])
    
    print(f"    Done: fitted on train, applied to the other sets")
    
    return train_imputed, test_imputed, val_imputed, external_imputed, imputer


def compute_propensity_scores(train_df, test_df, val_df, eicu_external):
    # Propensity models ps_k1 and ps_k2, fitted on the training split
    ps_models = {}
    ps_cols_k1, ps_cols_k2 = [], []
    for df in [train_df, test_df, val_df, eicu_external]:
        df['ps_k1'] = 0.0
        df['ps_k2'] = 0.0

    # ps_k1: P(RRT|bun_k1,ph_k1,pot_k1)
    ps_cols_k1 = [c for c in PS_FEATURES_K1 if c in train_df.columns]
    if ps_cols_k1:
        X_ps = train_df[ps_cols_k1].fillna(0)
        y_k1 = train_df[TARGET].values
        if len(np.unique(y_k1)) > 1:
            m1 = LogisticRegression(max_iter=1000, random_state=42)
            m1.fit(X_ps, y_k1)
            ps_models['k1'] = (m1, ps_cols_k1)
            for name, df in [('train', train_df), ('test', test_df), ('val', val_df), ('external', eicu_external)]:
                df['ps_k1'] = m1.predict_proba(df[ps_cols_k1].fillna(0))[:, 1]

    # ps_k2
    ps_cols_k2 = [c for c in PS_FEATURES_K2 if c in train_df.columns]
    if ps_cols_k2:
        X_ps = train_df[ps_cols_k2].fillna(0)
        y_k2 = train_df[TARGET].values
        if len(np.unique(y_k2)) > 1:
            m2 = LogisticRegression(max_iter=1000, random_state=42)
            m2.fit(X_ps, y_k2)
            ps_models['k2'] = (m2, ps_cols_k2)
            for name, df in [('train', train_df), ('test', test_df), ('val', val_df), ('external', eicu_external)]:
                df['ps_k2'] = m2.predict_proba(df[ps_cols_k2].fillna(0))[:, 1]

    return ps_models


class IPWStackingClassifier:
    # Stacking classifier; IPW weights apply only to the meta-learner
    # Meta-features from 5-fold out-of-fold predictions
    def __init__(self, estimators, final_estimator, cv=5):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.cv = cv
        self.fitted_estimators_ = []

    def fit(self, X, y, ps):
        # 1. Train base models on full data
        self.fitted_estimators_ = []
        for name, est in self.estimators:
            cloned = clone(est)
            cloned.fit(X, y)
            self.fitted_estimators_.append(cloned)

        # 2. Get OOF predictions for meta-features
        cv_splitter = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=42)
        X_meta = np.zeros((X.shape[0], len(self.estimators)))
        for i, (name, est) in enumerate(self.estimators):
            oof = cross_val_predict(clone(est), X, y, cv=cv_splitter, method='predict_proba')[:, 1]
            X_meta[:, i] = oof

        # 3. Calculate IPW weights via overlap-region trimming (Crump et al. 2009)
        # Stays with ps outside [trim_lo, trim_hi] get zero weight (overlap trimming);
        # this replaced clipping of ps to [0.05, 0.95] and of weights to [0.1, 10].
        # See secondary_analyses/overlap_trimming_ipw.py.
        p_t1 = y.mean()
        p_t0 = 1 - p_t1
        trim_lo, trim_hi = 0.1, 0.9
        in_overlap = (ps >= trim_lo) & (ps <= trim_hi)
        ps_clipped = np.clip(ps, trim_lo, trim_hi)
        w = np.where(y == 1, p_t1 / ps_clipped, p_t0 / (1 - ps_clipped))
        w = np.where(in_overlap, w, 0.0)  # zero weight outside the overlap region
        nonzero_mean = w[w > 0].mean() if (w > 0).any() else 1.0
        w = w / nonzero_mean  # mean weight 1 among weighted stays

        # 4. Fit final estimator with IPW weights
        self.final_estimator.fit(X_meta, y, sample_weight=w)
        return self

    def predict_proba(self, X):
        X_meta = np.zeros((X.shape[0], len(self.estimators)))
        for i, est in enumerate(self.fitted_estimators_):
            X_meta[:, i] = est.predict_proba(X)[:, 1]
        return self.final_estimator.predict_proba(X_meta)


def build_base_estimators(scale_pos, cost_ratio=1.5, lgb_params=None):
    # The five base learners (LightGBM, XGBoost, random forest, CatBoost, extra trees)
    if lgb_params is None:
        lgb_params = {
            'n_estimators': 100, 'max_depth': 5, 'min_child_samples': 20,
            'feature_fraction': 0.7, 'bagging_fraction': 0.8, 'bagging_freq': 5,
            'reg_alpha': 0.1, 'reg_lambda': 1.0, 'scale_pos_weight': scale_pos,
            'random_state': 42, 'verbose': -1, 'n_jobs': -1,
        }

    base = [
        ('lgb', lgb.LGBMClassifier(**lgb_params)),
        ('rf', RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=8,
            class_weight={0: 1, 1: cost_ratio},  # Cost-sensitive
            random_state=42,
            n_jobs=-1
        )),
    ]

    if HAS_XGB:
        # XGBoost with regularisation
        base.insert(1, ('xgb', xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.1,
            reg_lambda=1.0,
            min_child_weight=5,
            scale_pos_weight=scale_pos,
            random_state=42,
            verbosity=0,
            n_jobs=-1
        )))

    # CatBoost
    if HAS_CATBOOST:
        base.append(('catboost', CatBoostClassifier(
            depth=4,
            iterations=200,
            learning_rate=0.05,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=0,
            auto_class_weights='Balanced',
            eval_metric='AUC',
        )))
    else:
        # Fallback if CatBoost is not installed: a LightGBM variant
        base.append(('lgb_v2', lgb.LGBMClassifier(
            max_depth=6,
            n_estimators=120,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.7,
            colsample_bytree=0.6,
            class_weight='balanced',
            random_state=123,
            verbose=-1
        )))

    # Extra trees (fifth base learner)
    base.append(('extra_trees', ExtraTreesClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=20,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )))
    return base


def train_model(train_df, val_df, features, cost_ratio=1.5, use_focal_loss=False, best_params=None):
    # Fit the stacking model: five tree learners, then a weighted logistic regression
    print("\n" + "=" * 60)
    print("3. Training the stacking model (5 learners -> LR with IPW)")
    print("=" * 60)
    print(f"  Cost-sensitive learning, cost_ratio={cost_ratio}")

    X_train = train_df[features].fillna(0)
    y_train = train_df[TARGET].values
    
    # Class weights
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    base_weight = n_neg / max(1, n_pos)
    
    scale_pos = min(base_weight * cost_ratio, 10.0)  # capped at 10
    
    print(f"  Classes: negative={n_neg}, positive={n_pos}")
    print(f"  Class weight: base={base_weight:.2f}, cost_ratio={cost_ratio}, final={scale_pos:.2f}")
    
    # Extract propensity scores for IPW
    if 'ps_k2' in train_df.columns:
        ps_train = train_df['ps_k2'].values
    elif 'ps_k1' in train_df.columns:
        ps_train = train_df['ps_k1'].values
    else:
        ps_train = np.full(len(y_train), 0.5)

    scaler = StandardScaler()
    # Keep feature names
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=features,
        index=X_train.index
    )  # fitted on the training split

    # LightGBM: cost-sensitive and regularised
    lgb_params = {
        'n_estimators': 100,
        'max_depth': 5,
        'min_child_samples': 20,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'scale_pos_weight': scale_pos,
        'random_state': 42,
        'verbose': -1,
        'n_jobs': -1
    }
    
    # Optional parameters from Optuna override the defaults
    if best_params:
        for key in ['max_depth', 'n_estimators', 'learning_rate', 'num_leaves', 
                    'min_child_samples', 'reg_alpha', 'reg_lambda', 'subsample', 'colsample_bytree']:
            if key in best_params:
                lgb_params[key] = best_params[key]
        # Optuna names -> LightGBM names
        if 'subsample' in best_params:
            lgb_params['bagging_fraction'] = best_params['subsample']
        if 'colsample_bytree' in best_params:
            lgb_params['feature_fraction'] = best_params['colsample_bytree']
        print(f"  Using Optuna parameters: {best_params}")
    
    # Optional focal loss
    if use_focal_loss:
        print("  Using focal loss")
        lgb_params['objective'] = lambda y_pred, dtrain: focal_loss_lgb(y_pred, dtrain)

    base = build_base_estimators(scale_pos, cost_ratio=cost_ratio, lgb_params=lgb_params)

    model = IPWStackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(
            C=0.5,
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        ),
        cv=5
    )
    model.fit(X_train_scaled, y_train, ps=ps_train)
    return model, scaler


def tune_threshold_on_val(model, scaler, val_df, features, thresholds=None):
    # Choose the decision threshold on the validation split (never the test split)
    if thresholds is None:
        thresholds = np.arange(0.35, 0.71, 0.02)
    X_val = val_df[features].fillna(0)
    y_val = val_df[TARGET].values
    # Keep feature names
    X_val_s = pd.DataFrame(scaler.transform(X_val), columns=features, index=X_val.index)
    proba = model.predict_proba(X_val_s)[:, 1]
    best_t, best_acc = 0.5, 0.0
    for t in thresholds:
        pred = (proba >= t).astype(int)
        acc = accuracy_score(y_val, pred)
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t, best_acc


def evaluate(model, scaler, df, features, name="Set", threshold=0.5, proba_override=None):
    # Accuracy, AUC, sensitivity, specificity, PPV and NPV at a given threshold
    X = df[features].fillna(0)
    y = df[TARGET].values
    # Keep feature names
    X_scaled = pd.DataFrame(scaler.transform(X), columns=features, index=X.index)
    
    # Optional externally supplied (e.g. recalibrated) probabilities
    if proba_override is not None:
        proba = proba_override
    else:
        proba = model.predict_proba(X_scaled)[:, 1]
    
    pred = (proba >= threshold).astype(int)

    # Basic metrics
    acc = accuracy_score(y, pred)
    try:
        auc = roc_auc_score(y, proba)
    except:
        auc = 0.5
    
    # Confusion-matrix metrics
    cm = confusion_matrix(y, pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    f1 = 2 * ppv * sensitivity / (ppv + sensitivity) if (ppv + sensitivity) > 0 else 0
    
    # Youden's index
    youden = sensitivity + specificity - 1
    
    print(f"\n{name} (threshold={threshold:.3f}):")
    print(f"  Accuracy:    {acc:.4f}")
    print(f"  AUC:      {auc:.4f}")
    print(f"  Classification metrics:")
    print(f"    Sensitivity: {sensitivity:.4f}")
    print(f"    Specificity: {specificity:.4f}")
    print(f"    PPV (Precision):             {ppv:.4f}")
    print(f"    NPV:                         {npv:.4f}")
    print(f"    F1-Score:                    {f1:.4f}")
    print(f"    Youden Index:                {youden:.4f}")
    print(f"\nConfusion matrix (TN={tn}, FP={fp}, FN={fn}, TP={tp}):")
    print(confusion_matrix(y, pred))
    print(f"  Missed (FN/(FN+TP)): {fn/(fn+tp)*100:.1f}%" if (fn+tp) > 0 else "  Missed: N/A")
    print(f"  False alarms (FP/(FP+TN)): {fp/(fp+tn)*100:.1f}%" if (fp+tn) > 0 else "  False alarms: N/A")
    
    return {
        'accuracy': acc, 
        'auc': auc, 
        'n': len(df),
        'sensitivity': sensitivity,
        'specificity': specificity,
        'ppv': ppv,
        'npv': npv,
        'f1': f1,
        'youden': youden,
        'threshold': threshold,
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
    }


def main():
    mimic, eicu = load_and_prepare()
    train_df, test_df, val_df, eicu_external = fuse_and_split(mimic, eicu)

    # Median imputation after the split, before the propensity models
    all_features = BASE_FEATURES + DERIVED_FEATURES + ['ps_k1', 'ps_k2']
    train_df, test_df, val_df, eicu_external, _ = leakage_safe_impute(
        train_df, test_df, val_df, eicu_external, all_features
    )

    # Auxiliary propensity models (training split only)
    print("\n" + "=" * 60)
    print("2.5 Propensity models ps_k1, ps_k2 (fitted on train only)")
    print("=" * 60)
    ps_models = compute_propensity_scores(train_df, test_df, val_df, eicu_external)
    print("  ps_k1, ps_k2 added")

    # Feature list (with derived predictors)
    FEATURES = build_feature_list(train_df)
    print(f"  Features: {len(FEATURES)} ({', '.join([f for f in FEATURES if f not in BASE_FEATURES][:6])}...)")

    # ========================================================================
    # Optional Optuna search and SHAP-based feature selection
    # ========================================================================
    OPTIMIZE = True  # SHAP-based feature selection on
    USE_OPTUNA = False  # Optuna off for the reported results
    best_params = None
    
    # Optuna search (only if USE_OPTUNA is True)
    if OPTIMIZE and USE_OPTUNA:
        print("\n" + "=" * 60)
        print("Optuna hyperparameter search")
        print("=" * 60)
        
        # Training data
        feature_cols = FEATURES
        X_opt = train_df[feature_cols].fillna(0).values
        y_opt = train_df[TARGET].values
        
        # Run Optuna (50 trials)
        best_params = optuna_hyperparameter_search(X_opt, y_opt, n_trials=50)
        
        if best_params:
            print(f"\n  Best parameters found")
        else:
            print(f"\n  Optuna not installed or failed; using defaults")
    elif OPTIMIZE and not USE_OPTUNA:
        print("\n" + "=" * 60)
        print("Optuna off (USE_OPTUNA=False)")
        print("=" * 60)
        best_params = None
    
    # SHAP-based feature selection
    if OPTIMIZE:
        print("\n" + "=" * 60)
        print("SHAP-based feature selection")
        print("=" * 60)
        
        feature_cols = FEATURES
        X_opt = train_df[feature_cols].fillna(0).values
        y_opt = train_df[TARGET].values
        
        selected_idx, selected_features = shap_feature_selection(
            X_opt, y_opt, feature_cols, min_importance=0.005
        )
        
        if selected_features and len(selected_features) < len(feature_cols):
            # Keep all features if fewer than 10 are selected
            if len(selected_features) >= 10:
                print(f"\n  Features: {len(feature_cols)} -> {len(selected_features)}")
                FEATURES = selected_features
            else:
                print(f"\n  Warning: only {len(selected_features)} features selected; keeping all {len(feature_cols)}")
        else:
            print(f"\n  All features kept ({len(feature_cols)})")

    # Supplementary analysis: only the top 10 predictors by stacking-consistent SHAP importance
    # (secondary_analyses/stacking_consistent_shap_results.json, global_importance_new_stacking_consistent)
    FEATURES = ['aki_stage_creat', 'bun_creat_ratio_k2', 'ph_change', 'creat_k1', 'renal_deterioration', 'uo_k1', 'creat', 'aki_stage_uo', 'egfr_decline_k2', 'pot_k1']
    print(f"\n  [Supplementary] predictors limited to the top 10: {FEATURES}")

    # ========================================================================
    # Check for predictors that alone predict the outcome too well
    # ========================================================================
    def sanity_check_features(X_train, y_train, feature_names):
        # Flag predictors with single-feature AUC above the limit
        from sklearn.metrics import roc_auc_score
        print("\n=== Single-feature AUC check ===")
        suspicious = []
        for i, name in enumerate(feature_names):
            try:
                col_auc = roc_auc_score(y_train, X_train[:, i])
                if col_auc > 0.85 or col_auc < 0.15:
                    suspicious.append((name, col_auc))
                    print(f"  Warning: {name} single-feature AUC={col_auc:.4f}")
            except:
                pass
        if not suspicious:
            print("  All predictors below the limit")
        return suspicious
    
    # Run the check
    X_train_check = train_df[FEATURES].fillna(0).values
    y_train_check = train_df[TARGET].values
    suspicious_features = sanity_check_features(X_train_check, y_train_check, FEATURES)
    
    if suspicious_features:
        print(f"\n  Warning: {len(suspicious_features)} predictors above the limit")
        for name, auc in suspicious_features:
            print(f"    - {name}: AUC={auc:.4f}")

    # Fit with cost-sensitive class weights
    model, scaler = train_model(train_df, val_df, FEATURES, cost_ratio=1.5, use_focal_loss=False, 
                                 best_params=best_params if OPTIMIZE else None)

    # ========================================================================
    # Threshold search on the validation split
    # ========================================================================
    print("\n" + "=" * 60)
    print("3.5 Threshold search (validation split only)")
    print("=" * 60)
    
    # Validation probabilities
    X_val = val_df[FEATURES].fillna(0)
    y_val = val_df[TARGET].values
    # Keep feature names
    X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=FEATURES, index=X_val.index)
    prob_val = model.predict_proba(X_val_scaled)[:, 1]
    
    # Test and held-out probabilities
    X_test = test_df[FEATURES].fillna(0)
    y_test = test_df[TARGET].values
    # Keep feature names
    prob_test = model.predict_proba(pd.DataFrame(scaler.transform(X_test), columns=FEATURES, index=X_test.index))[:, 1]
    
    X_ext = eicu_external[FEATURES].fillna(0)
    y_ext = eicu_external[TARGET].values
    # Keep feature names
    prob_ext = model.predict_proba(pd.DataFrame(scaler.transform(X_ext), columns=FEATURES, index=X_ext.index))[:, 1]
    
    # Threshold rules
    threshold_results = find_optimal_thresholds(y_val, prob_val)
    
    print("\n  Operating points (validation split)")
    print("  " + "-" * 70)
    print(f"  {'rule':<15} {'threshold':>8} {'sens':>10} {'spec':>10} {'acc':>10} {'note'}")
    print("  " + "-" * 70)
    
    for key, val in threshold_results.items():
        if val is None:
            continue
        sens = val.get('sensitivity', 0)
        spec = val.get('specificity', 0)
        acc = val.get('accuracy', 0)
        t = val.get('threshold', 0)
        note = ""
        if key == 'youden':
            note = "Youden optimum"
        elif key == 'f1':
            note = f"F1={val.get('f1', 0):.3f}"
        elif key == 'old_0.59':
            note = "fixed 0.59"
        elif key == 'accuracy_opt':
            note = "accuracy optimum"
        elif key == 'balanced':
            note = "balanced"
        elif 'clinical' in key:
            note = f"sensitivity constraint"
        print(f"  {key:<15} {t:>8.3f} {sens:>10.3f} {spec:>10.3f} {acc:>10.3f}  {note}")
    
    print("  " + "-" * 70)
    
    # Balanced threshold (stored as 'threshold'; the reported results use 0.59)
    best_threshold = threshold_results['balanced']['threshold']
    old_threshold = 0.59
    
    print(f"\n  Thresholds: fixed {old_threshold:.2f}, balanced {best_threshold:.3f}")
    print(f"    Balanced: accuracy {threshold_results['balanced']['accuracy']:.3f}")
    print(f"    Balanced: sensitivity {threshold_results['balanced']['sensitivity']:.3f}")
    
    # ========================================================================
    # Isotonic recalibration
    # ========================================================================
    print("\n" + "=" * 60)
    print("3.6 Isotonic recalibration")
    print("=" * 60)
    
    prob_val_cal, prob_test_cal, prob_ext_cal, calibrator = calibrate_predictions(
        y_val, prob_val, prob_test, prob_ext
    )
    
    # Threshold search on recalibrated probabilities
    threshold_results_cal = find_optimal_thresholds(y_val, prob_val_cal)
    best_threshold_cal = threshold_results_cal['youden']['threshold']
    
    print(f"\n  Youden threshold after recalibration: {best_threshold_cal:.3f}")
    print(f"    Sensitivity: {threshold_results_cal['youden']['sensitivity']:.3f}")
    print(f"    Specificity: {threshold_results_cal['youden']['specificity']:.3f}")

    # Save the model with thresholds, calibrator and propensity models
    import joblib
    ckpt = {
        'model': model, 
        'scaler': scaler, 
        'features': FEATURES, 
        'threshold': best_threshold,              # balanced threshold (raw scale)
        'threshold_calibrated': best_threshold_cal,  # threshold after recalibration
        'calibrator': calibrator,                 # isotonic calibrator
        'ps_models': ps_models,
        'threshold_results': threshold_results,   # all threshold rules
        'old_threshold': old_threshold,           # fixed 0.59 (reported)
    }
    joblib.dump(ckpt, os.path.join(OUTPUT_DIR, 'fusion_stacking.pkl'))
    print(f"\n  Saved: fusion_stacking.pkl")

    # ========================================================================
    # Evaluation
    # ========================================================================
    
    # Training split (overfitting check only)
    print("\n" + "=" * 60)
    print("3.9 Overfitting check: training split")
    print("=" * 60)
    train_metrics = evaluate(model, scaler, train_df, FEATURES, "Train", threshold=best_threshold)
    
    # ========================================================================
    # Internal test split at several thresholds
    # ========================================================================
    print("\n" + "=" * 60)
    print("4. Internal test split")
    print("=" * 60)
    
    print("\n--- Fixed threshold (tau=0.59, reported) ---")
    internal_old = evaluate(model, scaler, test_df, FEATURES, "Test (0.59)", threshold=old_threshold)
    
    print("\n--- Balanced threshold ---")
    internal_new = evaluate(model, scaler, test_df, FEATURES, "Test (balanced)", threshold=best_threshold)
    
    print("\n--- Accuracy-optimal threshold ---")
    acc_opt_threshold = threshold_results['accuracy_opt']['threshold']
    internal_acc_opt = evaluate(model, scaler, test_df, FEATURES, "Test (accuracy-optimal)", threshold=acc_opt_threshold)
    
    print("\n--- Recalibrated threshold ---")
    internal_cal = evaluate(model, scaler, test_df, FEATURES, "Test (recalibrated)", 
                           threshold=best_threshold_cal, proba_override=prob_test_cal)

    # Held-out eICU patients
    print("\n" + "=" * 60)
    print("5. Held-out eICU patients")
    print("=" * 60)
    
    print("\n--- Fixed threshold (tau=0.59, reported) ---")
    external_old = evaluate(model, scaler, eicu_external, FEATURES, "eICU (0.59)", threshold=old_threshold)
    
    print("\n--- Balanced threshold ---")
    external_new = evaluate(model, scaler, eicu_external, FEATURES, "eICU (balanced)", threshold=best_threshold)
    
    print("\n--- Accuracy-optimal threshold ---")
    external_acc_opt = evaluate(model, scaler, eicu_external, FEATURES, "eICU (accuracy-optimal)", threshold=acc_opt_threshold)
    
    print("\n--- Recalibrated threshold ---")
    external_cal = evaluate(model, scaler, eicu_external, FEATURES, "eICU (recalibrated)", 
                           threshold=best_threshold_cal, proba_override=prob_ext_cal)

    # ========================================================================
    # Collect results
    # ========================================================================
    results = {
        'train': train_metrics,
        'internal_test_old': internal_old,
        'internal_test_balanced': internal_new,
        'internal_test_acc_opt': internal_acc_opt,
        'internal_test_calibrated': internal_cal,
        'external_eicu_old': external_old,
        'external_eicu_balanced': external_new,
        'external_eicu_acc_opt': external_acc_opt,
        'external_eicu_calibrated': external_cal,
        'thresholds': {
            'old': old_threshold,
            'balanced': best_threshold,
            'accuracy_opt': acc_opt_threshold,
            'calibrated': best_threshold_cal,
            'all_options': {k: v for k, v in threshold_results.items() if v is not None}
        },
        'train_size': len(train_df),
        'test_size': len(test_df),
        'val_size': len(val_df),
        'eicu_external_size': len(eicu_external),
        'fusion_total': len(train_df) + len(test_df) + len(val_df),
        'features': FEATURES,
        'overfit_gap': train_metrics['accuracy'] - internal_new['accuracy'],
        'accuracy_improvement': {
            'internal': {
                'old': internal_old['accuracy'],
                'balanced': internal_new['accuracy'],
                'acc_opt': internal_acc_opt['accuracy'],
                'improvement_balanced': internal_new['accuracy'] - internal_old['accuracy'],
                'improvement_acc_opt': internal_acc_opt['accuracy'] - internal_old['accuracy']
            },
            'external': {
                'old': external_old['accuracy'],
                'balanced': external_new['accuracy'],
                'acc_opt': external_acc_opt['accuracy'],
                'improvement_balanced': external_new['accuracy'] - external_old['accuracy'],
                'improvement_acc_opt': external_acc_opt['accuracy'] - external_old['accuracy']
            }
        },
        'sensitivity_improvement': {
            'internal': {
                'old': internal_old['sensitivity'],
                'new': internal_new['sensitivity'],
                'improvement': internal_new['sensitivity'] - internal_old['sensitivity']
            },
            'external': {
                'old': external_old['sensitivity'],
                'new': external_new['sensitivity'],
                'improvement': external_new['sensitivity'] - external_old['sensitivity']
            }
        }
    }
    with open(os.path.join(OUTPUT_DIR, 'eval_results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=lambda x: float(x) if isinstance(x, np.floating) else x)

    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"\nThresholds: fixed {old_threshold:.2f}, balanced {best_threshold:.3f}")
    print(f"Accuracy-optimal threshold: {acc_opt_threshold:.3f}")
    print(f"\n[Internal test]")
    print(f"  0.59:      accuracy={internal_old['accuracy']:.3f}, sensitivity={internal_old['sensitivity']:.3f}, AUC={internal_old['auc']:.3f}")
    print(f"  balanced:  accuracy={internal_new['accuracy']:.3f}, sensitivity={internal_new['sensitivity']:.3f}, AUC={internal_new['auc']:.3f}")
    print(f"  acc-opt:   accuracy={internal_acc_opt['accuracy']:.3f}, sensitivity={internal_acc_opt['sensitivity']:.3f}, AUC={internal_acc_opt['auc']:.3f}")
    print(f"  Accuracy change (balanced): +{(internal_new['accuracy']-internal_old['accuracy'])*100:.1f}%")
    print(f"  Accuracy change (acc-opt): +{(internal_acc_opt['accuracy']-internal_old['accuracy'])*100:.1f}%")
    
    print(f"\n[Held-out eICU]")
    print(f"  0.59:      accuracy={external_old['accuracy']:.3f}, sensitivity={external_old['sensitivity']:.3f}, AUC={external_old['auc']:.3f}")
    print(f"  balanced:  accuracy={external_new['accuracy']:.3f}, sensitivity={external_new['sensitivity']:.3f}, AUC={external_new['auc']:.3f}")
    print(f"  acc-opt:   accuracy={external_acc_opt['accuracy']:.3f}, sensitivity={external_acc_opt['sensitivity']:.3f}, AUC={external_acc_opt['auc']:.3f}")
    print(f"  Accuracy change (balanced): +{(external_new['accuracy']-external_old['accuracy'])*100:.1f}%")
    print(f"  Accuracy change (acc-opt): +{(external_acc_opt['accuracy']-external_old['accuracy'])*100:.1f}%")
    
    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
