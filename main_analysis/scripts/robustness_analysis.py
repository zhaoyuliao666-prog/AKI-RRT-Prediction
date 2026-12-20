# Robustness of the saved model: bootstrap CIs, subgroups, feature perturbation, stability

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy.stats import norm
import joblib

# Silence warnings
warnings.filterwarnings('ignore')

# Add the script folder to the path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

# Functions and constants from the training script
from fusion_train_validate import (
    load_and_prepare, fuse_and_split, build_feature_list,
    leakage_safe_impute, compute_propensity_scores,
    TARGET, BASE_FEATURES, DERIVED_FEATURES,
    IPWStackingClassifier  # needed to unpickle the model
)

from sklearn.metrics import (
    roc_auc_score, accuracy_score, recall_score, f1_score,
    confusion_matrix, precision_score
)


# ============================================================================
# Settings
# ============================================================================
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'fusion_results')
MODEL_PATH = os.path.join(OUTPUT_DIR, 'fusion_stacking.pkl')

# Default threshold
DEFAULT_THRESHOLD = 0.59  # replaced by the threshold stored with the model


# ============================================================================
# Metrics
# ============================================================================
def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray, 
                        y_pred: np.ndarray) -> Dict[str, float]:
    # All evaluation metrics
    metrics = {}
    
    # AUC
    try:
        metrics['AUC'] = roc_auc_score(y_true, y_prob)
    except:
        metrics['AUC'] = 0.5
    
    # Accuracy
    metrics['Accuracy'] = accuracy_score(y_true, y_pred)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
    
    # Sensitivity (recall)
    metrics['Sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # Specificity
    metrics['Specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # F1-Score
    metrics['F1'] = f1_score(y_true, y_pred, zero_division=0)
    
    # NPV
    metrics['NPV'] = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    
    return metrics


# ============================================================================
# 1. Bootstrap 95% CI
# ============================================================================
def percentile_bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, 
                            y_pred: np.ndarray, n_bootstrap: int = 1000,
                            alpha: float = 0.05, seed: int = 42) -> Dict:
    # Percentile bootstrap 95% CIs
    np.random.seed(seed)
    n = len(y_true)
    
    # Point estimates
    metrics_orig = compute_all_metrics(y_true, y_prob, y_pred)
    
    # Bootstrap resampling
    boot_metrics = {k: [] for k in metrics_orig.keys()}
    
    for i in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        y_t = y_true[idx]
        y_p = y_prob[idx]
        y_d = y_pred[idx]
        
        # Both classes must be present
        if len(np.unique(y_t)) < 2:
            continue
        
        m = compute_all_metrics(y_t, y_p, y_d)
        for k, v in m.items():
            boot_metrics[k].append(v)
    
    # Percentile CI
    results = {}
    for metric_name, boot_values in boot_metrics.items():
        if len(boot_values) < 100:
            # Too few valid resamples
            results[metric_name] = {
                'point': metrics_orig[metric_name],
                'ci_lower': np.nan,
                'ci_upper': np.nan,
                'n_valid_bootstrap': len(boot_values)
            }
            continue
        
        boot_arr = np.array(boot_values)
        lower = np.percentile(boot_arr, 100 * alpha / 2)
        upper = np.percentile(boot_arr, 100 * (1 - alpha / 2))
        
        results[metric_name] = {
            'point': metrics_orig[metric_name],
            'ci_lower': lower,
            'ci_upper': upper,
            'n_valid_bootstrap': len(boot_values)
        }
    
    return results


def bca_bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, 
                     y_pred: np.ndarray, n_bootstrap: int = 1000,
                     alpha: float = 0.05, seed: int = 42,
                     jack_sample_size: int = 500) -> Dict:
    # BCa bootstrap 95% CIs (jackknife on a random subsample for speed)
    np.random.seed(seed)
    n = len(y_true)
    
    # Point estimates
    metrics_orig = compute_all_metrics(y_true, y_prob, y_pred)
    
    # Bootstrap resampling
    boot_metrics = {k: [] for k in metrics_orig.keys()}
    
    print(f"    Bootstrap ({n_bootstrap} resamples)...")
    for i in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        y_t = y_true[idx]
        y_p = y_prob[idx]
        y_d = y_pred[idx]
        
        if len(np.unique(y_t)) < 2:
            continue
        
        m = compute_all_metrics(y_t, y_p, y_d)
        for k, v in m.items():
            boot_metrics[k].append(v)
    
    # BCa
    results = {}
    
    # Jackknife on a subsample
    jack_n = min(jack_sample_size, n)
    jack_idx = np.random.choice(n, jack_n, replace=False) if jack_n < n else np.arange(n)
    
    print(f"    Jackknife ({jack_n} stays)...")
    
    for metric_name, boot_values in boot_metrics.items():
        if len(boot_values) < 100:
            results[metric_name] = {
                'point': metrics_orig[metric_name],
                'ci_lower': np.nan,
                'ci_upper': np.nan,
                'method': 'BCa (insufficient bootstrap)'
            }
            continue
        
        boot_arr = np.array(boot_values)
        
        # Bias correction (z0)
        prop_less = np.mean(boot_arr < metrics_orig[metric_name])
        # Avoid extreme values
        prop_less = np.clip(prop_less, 0.001, 0.999)
        z0 = norm.ppf(prop_less)
        
        # Acceleration (jackknife on sampled indices)
        jack_values = []
        for i in jack_idx:
            # Leave out stay i
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            y_t = y_true[mask]
            y_p = y_prob[mask]
            y_d = y_pred[mask]
            
            if len(np.unique(y_t)) < 2:
                jack_values.append(metrics_orig[metric_name])
                continue
            
            m = compute_all_metrics(y_t, y_p, y_d)
            jack_values.append(m[metric_name])
        
        jack_arr = np.array(jack_values)
        jack_mean = np.mean(jack_arr)
        
        # Acceleration a
        numerator = np.sum((jack_mean - jack_arr) ** 3)
        denominator = 6 * (np.sum((jack_mean - jack_arr) ** 2) ** 1.5)
        a = numerator / (denominator + 1e-10)
        
        # BCa percentiles
        z_alpha_lower = norm.ppf(alpha / 2)
        z_alpha_upper = norm.ppf(1 - alpha / 2)
        
        # Adjusted quantiles
        def bca_percentile(z_alpha):
            return norm.cdf(z0 + (z0 + z_alpha) / (1 - a * (z0 + z_alpha) + 1e-10))
        
        a1 = bca_percentile(z_alpha_lower)
        a2 = bca_percentile(z_alpha_upper)
        
        # Keep within the valid range
        a1 = np.clip(a1, 0.001, 0.999)
        a2 = np.clip(a2, 0.001, 0.999)
        
        lower = np.percentile(boot_arr, 100 * a1)
        upper = np.percentile(boot_arr, 100 * a2)
        
        results[metric_name] = {
            'point': metrics_orig[metric_name],
            'ci_lower': lower,
            'ci_upper': upper,
            'method': 'BCa'
        }
    
    return results


def run_bootstrap_analysis(y_test: np.ndarray, prob_test: np.ndarray,
                           y_ext: np.ndarray, prob_ext: np.ndarray,
                           threshold: float = 0.59, n_bootstrap: int = 1000,
                           use_bca: bool = False) -> Tuple[Dict, Dict]:
    # Bootstrap CIs for the internal test split and the held-out set
    print("\n" + "=" * 60)
    print("1. Bootstrap 95% CI")
    print("=" * 60)
    
    pred_test = (prob_test >= threshold).astype(int)
    pred_ext = (prob_ext >= threshold).astype(int)
    
    method = "BCa" if use_bca else "Percentile"
    print(f"  Method: {method} bootstrap")
    print(f"  Resamples: {n_bootstrap}")
    print(f"  Threshold: {threshold:.3f}")
    
    boot_func = bca_bootstrap_ci if use_bca else percentile_bootstrap_ci
    
    # Internal test split
    print(f"\n  Internal test (n={len(y_test)})...")
    results_test = boot_func(y_test, prob_test, pred_test, n_bootstrap=n_bootstrap)
    
    # Held-out set
    print(f"  Held-out (n={len(y_ext)})...")
    results_ext = boot_func(y_ext, prob_ext, pred_ext, n_bootstrap=n_bootstrap)
    
    return results_test, results_ext


# ============================================================================
# 2. Subgroup analysis
# ============================================================================
def subgroup_analysis(df: pd.DataFrame, y_true: np.ndarray, 
                      y_prob: np.ndarray, threshold: float = 0.59) -> pd.DataFrame:
    # Model performance by subgroup
    results = []
    y_pred = (y_prob >= threshold).astype(int)
    
    def add_subgroup(name: str, mask: np.ndarray):
        # Add one subgroup
        n = mask.sum()
        if n < 30:
            return  # too few stays
        
        y_t = y_true[mask]
        y_p = y_prob[mask]
        y_d = y_pred[mask]
        
        if len(np.unique(y_t)) < 2:
            return  # only one class
        
        metrics = compute_all_metrics(y_t, y_p, y_d)
        
        results.append({
            'Subgroup': name,
            'N': int(n),
            'Positive rate': f"{y_t.mean()*100:.1f}%",
            'AUC': metrics['AUC'],
            'Sensitivity': metrics['Sensitivity'],
            'Specificity': metrics['Specificity'],
            'Accuracy': metrics['Accuracy'],
            'F1': metrics['F1'],
        })
    
    # All
    add_subgroup('All', np.ones(len(y_true), dtype=bool))
    
    # Age
    if 'admission_age' in df.columns:
        age = df['admission_age'].values
        add_subgroup('Age 18-45', age < 45)
        add_subgroup('Age 45-65', (age >= 45) & (age < 65))
        add_subgroup('Age 65-80', (age >= 65) & (age < 80))
        add_subgroup('Age >=80', age >= 80)
    
    # Sex
    if 'gender' in df.columns:
        gender = df['gender'].values
        add_subgroup('Female', gender == 0)
        add_subgroup('Male', gender == 1)
    
    # SOFA
    if 'sofa_24hours' in df.columns:
        sofa = df['sofa_24hours'].values
        add_subgroup('SOFA 0-5 (mild)', sofa < 5)
        add_subgroup('SOFA 5-10 (moderate)', (sofa >= 5) & (sofa < 10))
        add_subgroup('SOFA >=10 (severe)', sofa >= 10)
    
    # AKI stage
    if 'aki_stage_creat' in df.columns:
        aki = df['aki_stage_creat'].values
        add_subgroup('AKI Stage 1', aki == 1)
        add_subgroup('AKI Stage 2', aki == 2)
        add_subgroup('AKI Stage 3', aki == 3)
    
    # Urine output
    if 'uo_k2' in df.columns:
        uo = df['uo_k2'].values
        add_subgroup('Oliguria (<0.5)', uo < 0.5)
        add_subgroup('Normal urine output (>=0.5)', uo >= 0.5)
    
    # Acidosis
    if 'ph_k2' in df.columns:
        ph = df['ph_k2'].values
        add_subgroup('Acidosis (pH<7.2)', ph < 7.2)
        add_subgroup('Normal pH (>=7.2)', ph >= 7.2)
    
    # Creatinine
    if 'creat_k2' in df.columns:
        creat = df['creat_k2'].values
        add_subgroup('Creatinine <2', creat < 2)
        add_subgroup('Creatinine 2-4', (creat >= 2) & (creat < 4))
        add_subgroup('Creatinine >=4', creat >= 4)
    
    return pd.DataFrame(results)


def run_subgroup_analysis(test_df: pd.DataFrame, y_test: np.ndarray,
                          prob_test: np.ndarray, ext_df: pd.DataFrame,
                          y_ext: np.ndarray, prob_ext: np.ndarray,
                          threshold: float = 0.59) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Run the subgroup analysis
    print("\n" + "=" * 60)
    print("2. Subgroup analysis")
    print("=" * 60)
    
    print(f"  Threshold: {threshold:.3f}")
    
    print(f"\n  Internal test...")
    results_test = subgroup_analysis(test_df, y_test, prob_test, threshold)
    
    print(f"  Held-out...")
    results_ext = subgroup_analysis(ext_df, y_ext, prob_ext, threshold)
    
    return results_test, results_ext


# ============================================================================
# 3. Leave-one-feature-out sensitivity
# ============================================================================
def feature_perturbation_analysis(model, scaler, X_test_df: pd.DataFrame,
                                  y_test: np.ndarray, 
                                  feature_names: List[str]) -> pd.DataFrame:
    # Set each feature to its training mean and record the change in AUC
    # Reference AUC
    X_scaled = pd.DataFrame(scaler.transform(X_test_df), 
                            columns=feature_names, 
                            index=X_test_df.index)
    base_prob = model.predict_proba(X_scaled)[:, 1]
    base_auc = roc_auc_score(y_test, base_prob)
    
    results = []
    
    for feat in feature_names:
        # Replace the feature by its mean
        X_perturbed = X_test_df.copy()
        X_perturbed[feat] = X_perturbed[feat].mean()
        
        X_scaled_p = pd.DataFrame(scaler.transform(X_perturbed),
                                  columns=feature_names,
                                  index=X_perturbed.index)
        
        try:
            perturbed_prob = model.predict_proba(X_scaled_p)[:, 1]
            perturbed_auc = roc_auc_score(y_test, perturbed_prob)
            delta = base_auc - perturbed_auc
        except:
            perturbed_auc = base_auc
            delta = 0.0
        
        # Impact level
        if delta > 0.01:
            impact = 'HIGH'
        elif delta > 0.005:
            impact = 'MEDIUM'
        elif delta > 0.001:
            impact = 'LOW'
        else:
            impact = 'MINIMAL'
        
        results.append({
            'feature': feat,
            'base_auc': base_auc,
            'perturbed_auc': perturbed_auc,
            'auc_drop': delta,
            'auc_drop_pct': delta / base_auc * 100 if base_auc > 0 else 0,
            'impact': impact,
        })
    
    return pd.DataFrame(results).sort_values('auc_drop', ascending=False)


def run_feature_perturbation(model, scaler, test_df: pd.DataFrame,
                             y_test: np.ndarray, 
                             feature_names: List[str]) -> pd.DataFrame:
    # Run the leave-one-feature-out analysis
    print("\n" + "=" * 60)
    print("3. Leave-one-feature-out sensitivity")
    print("=" * 60)
    
    X_test = test_df[feature_names].fillna(0)
    
    print(f"  Features: {len(feature_names)}")
    print(f"  Test stays: {len(y_test)}")
    
    results = feature_perturbation_analysis(model, scaler, X_test, y_test, feature_names)
    
    return results


# ============================================================================
# 4. Prediction stability
# ============================================================================
def cv_stability_analysis(y_test: np.ndarray, y_prob: np.ndarray,
                          n_repeats: int = 20, subsample_ratio: float = 0.8,
                          seed: int = 42) -> Dict:
    # Stability over repeated subsamples of the test split
    np.random.seed(seed)
    n = len(y_test)
    sample_size = int(subsample_ratio * n)
    
    aucs = []
    for i in range(n_repeats):
        idx = np.random.choice(n, sample_size, replace=False)
        y_t = y_test[idx]
        y_p = y_prob[idx]
        
        if len(np.unique(y_t)) < 2:
            continue
        
        auc = roc_auc_score(y_t, y_p)
        aucs.append(auc)
    
    aucs = np.array(aucs)
    
    return {
        'n_repeats': len(aucs),
        'subsample_ratio': subsample_ratio,
        'mean_auc': np.mean(aucs),
        'std_auc': np.std(aucs),
        'min_auc': np.min(aucs),
        'max_auc': np.max(aucs),
        'range_auc': np.max(aucs) - np.min(aucs),
        'cv_coefficient': np.std(aucs) / np.mean(aucs) if np.mean(aucs) > 0 else 0,
    }


def run_stability_analysis(y_test: np.ndarray, prob_test: np.ndarray,
                           y_ext: np.ndarray, prob_ext: np.ndarray,
                           n_repeats: int = 20) -> Tuple[Dict, Dict]:
    # Run the stability analysis
    print("\n" + "=" * 60)
    print("4. Prediction stability")
    print("=" * 60)
    
    print(f"  Repeats: {n_repeats}")
    print(f"  Subsample: 80%")
    
    print(f"\n  Internal test...")
    stability_test = cv_stability_analysis(y_test, prob_test, n_repeats=n_repeats)
    
    print(f"  Held-out...")
    stability_ext = cv_stability_analysis(y_ext, prob_ext, n_repeats=n_repeats)
    
    return stability_test, stability_ext


# ============================================================================
# Printing and saving
# ============================================================================
def print_bootstrap_results(results_test: Dict, results_ext: Dict):
    # Print bootstrap CIs
    print("\n" + "-" * 70)
    print(f"{'Metric':<15} {'Internal test':^25} {'Held-out eICU':^25}")
    print(f"{'':<15} {'Point   [95% CI]':^25} {'Point   [95% CI]':^25}")
    print("-" * 70)
    
    metrics = ['AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'F1', 'NPV']
    
    for metric in metrics:
        if metric in results_test and metric in results_ext:
            r_test = results_test[metric]
            r_ext = results_ext[metric]
            
            test_str = f"{r_test['point']:.3f} [{r_test['ci_lower']:.3f}, {r_test['ci_upper']:.3f}]"
            ext_str = f"{r_ext['point']:.3f} [{r_ext['ci_lower']:.3f}, {r_ext['ci_upper']:.3f}]"
            
            print(f"{metric:<15} {test_str:^25} {ext_str:^25}")
    
    print("-" * 70)


def print_subgroup_results(results_test: pd.DataFrame, results_ext: pd.DataFrame):
    # Print subgroup results
    def print_df(df: pd.DataFrame, name: str):
        print(f"\n  {name}:")
        print("-" * 85)
        print(f"{'Subgroup':<18} {'N':>6} {'Pos%':>8} {'AUC':>7} {'Sens':>7} {'Spec':>7} {'Acc':>7} {'F1':>7}")
        print("-" * 85)
        for _, row in df.iterrows():
            print(f"{row['Subgroup']:<18} {row['N']:>6} {row['Positive rate']:>8} "
                  f"{row['AUC']:.3f}   {row['Sensitivity']:.3f}   "
                  f"{row['Specificity']:.3f}   {row['Accuracy']:.3f}   {row['F1']:.3f}")
        print("-" * 85)
    
    print_df(results_test, 'Internal test')
    print_df(results_ext, 'Held-out eICU')


def print_perturbation_results(results: pd.DataFrame, top_n: int = 15):
    # Print leave-one-feature-out results
    print(f"\n  Top {top_n} most influential features:")
    print("-" * 60)
    print(f"{'Rank':<5} {'Feature':<25} {'AUC Drop':>10} {'Drop%':>8} {'Impact':>8}")
    print("-" * 60)
    
    for i, (_, row) in enumerate(results.head(top_n).iterrows()):
        print(f"{i+1:<5} {row['feature']:<25} {row['auc_drop']:.4f}     "
              f"{row['auc_drop_pct']:.2f}%   {row['impact']:>8}")
    
    print("-" * 60)
    
    # Counts
    high = (results['impact'] == 'HIGH').sum()
    medium = (results['impact'] == 'MEDIUM').sum()
    low = (results['impact'] == 'LOW').sum()
    minimal = (results['impact'] == 'MINIMAL').sum()
    
    print(f"\n  Impact levels: HIGH={high}, MEDIUM={medium}, LOW={low}, MINIMAL={minimal}")


def print_stability_results(stability_test: Dict, stability_ext: Dict):
    # Print stability results
    print("\n" + "-" * 60)
    print(f"{'Metric':<25} {'Internal test':>15} {'Held-out eICU':>15}")
    print("-" * 60)
    print(f"{'Mean AUC':<25} {stability_test['mean_auc']:.4f}           {stability_ext['mean_auc']:.4f}")
    print(f"{'Std AUC':<25} {stability_test['std_auc']:.4f}           {stability_ext['std_auc']:.4f}")
    print(f"{'Min AUC':<25} {stability_test['min_auc']:.4f}           {stability_ext['min_auc']:.4f}")
    print(f"{'Max AUC':<25} {stability_test['max_auc']:.4f}           {stability_ext['max_auc']:.4f}")
    print(f"{'Range':<25} {stability_test['range_auc']:.4f}           {stability_ext['range_auc']:.4f}")
    print(f"{'CV Coefficient':<25} {stability_test['cv_coefficient']*100:.2f}%          {stability_ext['cv_coefficient']*100:.2f}%")
    print("-" * 60)


def save_results(output_path: str, 
                 bootstrap_test: Dict, bootstrap_ext: Dict,
                 subgroup_test: pd.DataFrame, subgroup_ext: pd.DataFrame,
                 perturbation: pd.DataFrame,
                 stability_test: Dict, stability_ext: Dict,
                 threshold: float):
    # Save all results to CSV and JSON
    
    # 1. Bootstrap CIs
    bootstrap_rows = []
    for metric in ['AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'F1', 'NPV']:
        row = {
            'Metric': metric,
            'Test_Point': bootstrap_test.get(metric, {}).get('point', np.nan),
            'Test_CI_Lower': bootstrap_test.get(metric, {}).get('ci_lower', np.nan),
            'Test_CI_Upper': bootstrap_test.get(metric, {}).get('ci_upper', np.nan),
            'External_Point': bootstrap_ext.get(metric, {}).get('point', np.nan),
            'External_CI_Lower': bootstrap_ext.get(metric, {}).get('ci_lower', np.nan),
            'External_CI_Upper': bootstrap_ext.get(metric, {}).get('ci_upper', np.nan),
        }
        bootstrap_rows.append(row)
    
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    
    # 2. Subgroups
    subgroup_test_copy = subgroup_test.copy()
    subgroup_test_copy['Dataset'] = 'Internal test'
    subgroup_ext_copy = subgroup_ext.copy()
    subgroup_ext_copy['Dataset'] = 'Held-out eICU'
    subgroup_all = pd.concat([subgroup_test_copy, subgroup_ext_copy], ignore_index=True)
    
    # 3. CSV files
    csv_path = output_path.replace('.csv', '_bootstrap.csv')
    bootstrap_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n  Bootstrap CIs saved to: {csv_path}")
    
    subgroup_path = output_path.replace('.csv', '_subgroup.csv')
    subgroup_all.to_csv(subgroup_path, index=False, encoding='utf-8-sig')
    print(f"  Subgroups saved to: {subgroup_path}")
    
    perturbation_path = output_path.replace('.csv', '_perturbation.csv')
    perturbation.to_csv(perturbation_path, index=False, encoding='utf-8-sig')
    print(f"  Leave-one-feature-out saved to: {perturbation_path}")
    
    # 4. Full JSON
    json_path = output_path.replace('.csv', '.json')
    full_results = {
        'threshold': threshold,
        'bootstrap_ci': {
            'internal_test': bootstrap_test,
            'external_validation': bootstrap_ext,
        },
        'subgroup_analysis': {
            'internal_test': subgroup_test.to_dict('records'),
            'external_validation': subgroup_ext.to_dict('records'),
        },
        'feature_perturbation': perturbation.to_dict('records'),
        'stability': {
            'internal_test': stability_test,
            'external_validation': stability_ext,
        }
    }
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False, 
                  default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
    print(f"  Full results saved to: {json_path}")


# ============================================================================
# Main
# ============================================================================
def main():
    print("=" * 70)
    print("Robustness analysis")
    print("=" * 70)
    
    # ========================================================================
    # Load the model
    # ========================================================================
    print("\nLoading the model...")
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}\nRun fusion_train_validate.py first")
    
    model_data = joblib.load(MODEL_PATH)
    
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['features']
    threshold = model_data.get('threshold', 0.59)
    
    print(f"  Model loaded")
    print(f"  Features: {len(feature_names)}")
    print(f"  Threshold: {threshold:.3f}")
    
    # Keys stored with the model
    print(f"  Model keys: {list(model_data.keys())}")
    
    # ========================================================================
    # Data and split as in training
    # ========================================================================
    print("\nLoading data (same split as training)...")
    
    mimic, eicu = load_and_prepare()
    train_df, test_df, val_df, eicu_external = fuse_and_split(mimic, eicu, seed=123)
    
    # Median imputation (training split)
    all_features = BASE_FEATURES + DERIVED_FEATURES + ['ps_k1', 'ps_k2']
    train_df, test_df, val_df, eicu_external, _ = leakage_safe_impute(
        train_df, test_df, val_df, eicu_external, all_features
    )
    
    # Propensity models
    compute_propensity_scores(train_df, test_df, val_df, eicu_external)
    
    print(f"  Train: {len(train_df)}")
    print(f"  Test: {len(test_df)}")
    print(f"  Validation: {len(val_df)}")
    print(f"  Held-out: {len(eicu_external)}")
    
    # ========================================================================
    # Predictions
    # ========================================================================
    print("\nPredicting...")
    
    # Test split
    X_test = test_df[feature_names].fillna(0)
    y_test = test_df[TARGET].values
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), 
                                  columns=feature_names, index=X_test.index)
    prob_test = model.predict_proba(X_test_scaled)[:, 1]
    
    # Held-out set
    X_ext = eicu_external[feature_names].fillna(0)
    y_ext = eicu_external[TARGET].values
    X_ext_scaled = pd.DataFrame(scaler.transform(X_ext), 
                                 columns=feature_names, index=X_ext.index)
    prob_ext = model.predict_proba(X_ext_scaled)[:, 1]
    
    print(f"  Internal test AUC: {roc_auc_score(y_test, prob_test):.4f}")
    print(f"  Held-out AUC: {roc_auc_score(y_ext, prob_ext):.4f}")
    
    # ========================================================================
    # 1. Bootstrap 95% CI
    # ========================================================================
    # Percentile method (faster than BCa)
    bootstrap_test, bootstrap_ext = run_bootstrap_analysis(
        y_test, prob_test, y_ext, prob_ext,
        threshold=threshold, n_bootstrap=1000, use_bca=False
    )
    print_bootstrap_results(bootstrap_test, bootstrap_ext)
    
    # ========================================================================
    # 2. Subgroups
    # ========================================================================
    subgroup_test, subgroup_ext = run_subgroup_analysis(
        test_df, y_test, prob_test,
        eicu_external, y_ext, prob_ext,
        threshold=threshold
    )
    print_subgroup_results(subgroup_test, subgroup_ext)
    
    # ========================================================================
    # 3. Leave-one-feature-out
    # ========================================================================
    perturbation_results = run_feature_perturbation(
        model, scaler, test_df, y_test, feature_names
    )
    print_perturbation_results(perturbation_results, top_n=15)
    
    # ========================================================================
    # 4. Stability
    # ========================================================================
    stability_test, stability_ext = run_stability_analysis(
        y_test, prob_test, y_ext, prob_ext, n_repeats=20
    )
    print_stability_results(stability_test, stability_ext)
    
    # ========================================================================
    # Save
    # ========================================================================
    output_path = os.path.join(OUTPUT_DIR, 'robustness_report.csv')
    save_results(
        output_path,
        bootstrap_test, bootstrap_ext,
        subgroup_test, subgroup_ext,
        perturbation_results,
        stability_test, stability_ext,
        threshold
    )
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("Done")
    print("=" * 70)
    print(f"\nResults saved to {OUTPUT_DIR}:")
    print(f"  - robustness_report.json (all results)")
    print(f"  - robustness_report_bootstrap.csv (Bootstrap CI)")
    print(f"  - robustness_report_subgroup.csv (subgroups)")
    print(f"  - robustness_report_perturbation.csv (leave-one-feature-out)")


if __name__ == '__main__':
    main()
