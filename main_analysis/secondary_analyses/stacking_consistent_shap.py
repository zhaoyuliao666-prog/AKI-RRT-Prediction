# SHAP attributions for the full stacking model, not one base learner
import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fusion_train_validate import (  # noqa: E402
    load_and_prepare, fuse_and_split, leakage_safe_impute,
    IPWStackingClassifier, OUTPUT_DIR, BASE_FEATURES, DERIVED_FEATURES,
)


def diverging_cmap():
    # Purple-to-green diverging colour map for the SHAP figures
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "purple_sage_diverging",
        ["#2C1C4A", "#6A43B1", "#9B80CB", "#F3F4F6", "#6ECFA8", "#43B185", "#328564"], N=256)


import __main__ as _main_mod  # noqa: E402
_main_mod.IPWStackingClassifier = IPWStackingClassifier

CKPT_PATH = os.path.join(OUTPUT_DIR, "fusion_stacking.pkl")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(OUT_DIR, "stacking_consistent_shap_results.json")
N_QUAD_STEPS = 200  # midpoint-rule steps for the path integral


def _sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))


def base_learner_margin_shap(est, X_eval):
    # TreeSHAP for one base learner, in its native output space
    is_bagging = est.__class__.__name__ in ("RandomForestClassifier", "ExtraTreesClassifier")

    explainer = shap.TreeExplainer(est)  # default: tree_path_dependent, model_output='raw'
    sv_raw = explainer.shap_values(X_eval)
    phi = np.array(sv_raw[1]) if isinstance(sv_raw, list) else np.array(sv_raw)
    if phi.ndim == 3:
        phi = phi[1] if phi.shape[0] == 2 else phi[..., 1]

    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        arr = np.array(base_value).reshape(-1)
        base_value = float(arr[1]) if len(arr) == 2 else float(arr[-1])
    else:
        base_value = float(base_value)

    # Check: raw TreeSHAP must add up to the learner's own output space
    # (probability for bagging, margin for boosting)
    recon = base_value + phi.sum(axis=1)
    proba_recon = recon if is_bagging else _sigmoid(recon)
    proba_actual = est.predict_proba(X_eval)[:, 1]
    err = float(np.max(np.abs(proba_recon - proba_actual)))
    if err > 1e-6:
        print(f"    [debug] est={type(est)}, is_bagging={is_bagging}, sv_raw_type={type(sv_raw)}, "
              f"phi.shape={phi.shape}, base_value={base_value}, "
              f"worst_idx={int(np.argmax(np.abs(proba_recon - proba_actual)))}", flush=True)
        raise RuntimeError(f"SHAP reconstruction error too large ({err:.2e}); expected machine precision")

    return phi, base_value, is_bagging


def margin_shap_to_probability_shap(phi, base_value, is_bagging, n_steps=N_QUAD_STEPS):
    # Map boosting-margin SHAP values to probability space (bagging values unchanged)
    if is_bagging:
        base_proba = base_value
        s_bar = np.ones(phi.shape[0])
        return phi, base_proba, s_bar

    delta = phi.sum(axis=1)  # (n_eval,)
    ts = (np.arange(n_steps) + 0.5) / n_steps
    g_path = base_value + ts[:, None] * delta[None, :]             # (n_steps, n_eval)
    sdot = _sigmoid(g_path) * (1 - _sigmoid(g_path))                 # sigmoid derivative
    s_bar = sdot.mean(axis=0)                                        # (n_eval,) mean slope along the path
    prob_shap = s_bar[:, None] * phi                                  # (n_eval, n_features)
    base_proba = _sigmoid(base_value)
    return prob_shap, base_proba, s_bar


def compute_stacking_consistent_shap(ckpt, X_eval):
    model = ckpt["model"]
    names = [n for n, _ in model.estimators]
    coefs = model.final_estimator.coef_.reshape(-1)   # beta_m, m=1..5
    intercept = float(model.final_estimator.intercept_[0])

    n_eval, n_feat = X_eval.shape
    stack_shap = np.zeros((n_eval, n_feat))
    base_value = intercept
    per_learner = {}

    for beta_m, name, est in zip(coefs, names, model.fitted_estimators_):
        phi_m, base_value_m, is_bagging_m = base_learner_margin_shap(est, X_eval)
        prob_shap_m, base_proba_m, s_bar_m = margin_shap_to_probability_shap(phi_m, base_value_m, is_bagging_m)
        stack_shap += beta_m * prob_shap_m
        base_value += beta_m * base_proba_m
        per_learner[name] = {
            "beta": float(beta_m), "is_bagging": is_bagging_m,
            "base_value_native": base_value_m, "base_proba": float(base_proba_m),
            "mean_path_slope": float(s_bar_m.mean()),
        }

    return stack_shap, base_value, per_learner


def main():
    print("=" * 70)
    print("Stacking-consistent SHAP (Aumann-Shapley path integral)")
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
    ps_models = ckpt["ps_models"]
    for df in [train_df, test_df]:
        if "k1" in ps_models:
            m1, cols1 = ps_models["k1"]
            df["ps_k1"] = m1.predict_proba(df[cols1].fillna(0))[:, 1]
        if "k2" in ps_models:
            m2, cols2 = ps_models["k2"]
            df["ps_k2"] = m2.predict_proba(df[cols2].fillna(0))[:, 1]

    X_test = test_df[features].fillna(0)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=features, index=X_test.index)

    rng = np.random.RandomState(42)
    eval_idx = rng.choice(len(X_test_s), size=min(500, len(X_test_s)), replace=False)
    X_eval = X_test_s.iloc[eval_idx].reset_index(drop=True)

    print(f"Evaluation stays n={len(X_eval)}, predictors={len(features)}, steps={N_QUAD_STEPS}")
    print("Margin TreeSHAP for each of the 5 base learners, then path-integral composition...")

    stack_shap, base_value, per_learner = compute_stacking_consistent_shap(ckpt, X_eval)

    # -------- Checks: additivity and agreement with the model output --------
    # base_value + stack_shap reconstructs the meta-learner's linear predictor
    # eta = intercept + sum_m beta_m*z_m; compare with predict_proba after a sigmoid.
    eta_reconstructed = base_value + stack_shap.sum(axis=1)
    proba_reconstructed = _sigmoid(eta_reconstructed)
    proba_actual = model.predict_proba(X_eval)[:, 1]
    max_err = float(np.max(np.abs(proba_reconstructed - proba_actual)))
    mean_err = float(np.mean(np.abs(proba_reconstructed - proba_actual)))
    print(f"\nCheck: reconstructed probability vs model predict_proba")
    print(f"  Max error: {max_err:.2e}, mean error: {mean_err:.2e}")
    print(f"  (SHAP values are on the log-odds scale of the meta-learner)")

    # -------- Global importance: stacking-consistent vs LightGBM base learner --------
    mean_abs_stack = np.abs(stack_shap).mean(axis=0)
    new_rank = pd.Series(mean_abs_stack, index=features).sort_values(ascending=False)

    lgb_model = model.fitted_estimators_[0]  # order: lgb, xgb, rf, catboost, extra_trees
    old_explainer = shap.TreeExplainer(lgb_model)  # margin output, as in the earlier Fig. 8
    old_sv = old_explainer.shap_values(X_eval)
    if isinstance(old_sv, list):
        old_sv = old_sv[1]
    old_rank = pd.Series(np.abs(np.array(old_sv)).mean(axis=0), index=features).sort_values(ascending=False)

    print("\nTop 10 by global importance (stacking-consistent | LightGBM base learner):")
    print(f"  {'#':<3}{'Stacking-consistent':<28}{'LightGBM base learner':<28}")
    for i in range(10):
        print(f"  {i+1:<3}{new_rank.index[i]:<28}{old_rank.index[i]:<28}")

    top10_new = set(new_rank.index[:10])
    top10_old = set(old_rank.index[:10])
    overlap = len(top10_new & top10_old)
    print(f"\n  Top-10 overlap: {overlap}/10")

    # -------- Fig. 8: beeswarm --------
    plt.figure()
    shap.summary_plot(stack_shap, X_eval, max_display=15, show=False, cmap=diverging_cmap())
    plt.title("Stacking-Consistent SHAP (Full IPW-Weighted Ensemble)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Fig8_StackingConsistent_SHAP.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "Fig8_StackingConsistent_SHAP.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: Fig8_StackingConsistent_SHAP.pdf/.png")

    # -------- Fig. 9: dependence plots, top 4 --------
    top4 = list(new_rank.index[:4])
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, feat in zip(axes.flat, top4):
        idx = features.index(feat)
        vals = X_eval[feat].values
        sv = stack_shap[:, idx]
        ax.scatter(vals, sv, c=sv, cmap=diverging_cmap(), s=14, alpha=0.75)
        z = np.polyfit(vals, sv, 1)
        xs = np.linspace(vals.min(), vals.max(), 50)
        ax.plot(xs, np.poly1d(z)(xs), "k--", linewidth=1)
        ax.set_xlabel(feat, fontsize=11)
        ax.set_ylabel("Stacking-Consistent SHAP", fontsize=10)
        ax.set_title(f"Dependence: {feat}", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Fig9_StackingConsistent_Dependence.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "Fig9_StackingConsistent_Dependence.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: Fig9_StackingConsistent_Dependence.pdf/.png")

    results = {
        "method": "Aumann-Shapley path-integral composition through margin-space TreeSHAP "
                  f"({N_QUAD_STEPS}-step midpoint Riemann quadrature)",
        "verification": {
            "max_reconstruction_error": max_err,
            "mean_reconstruction_error": mean_err,
        },
        "meta_learner_coefficients": {n: float(c) for n, c in zip([n for n, _ in model.estimators], model.final_estimator.coef_.reshape(-1))},
        "per_learner": per_learner,
        "global_importance_new_stacking_consistent": new_rank.to_dict(),
        "global_importance_old_lightgbm_proxy": old_rank.to_dict(),
        "top10_overlap": overlap,
        "top10_new": list(top10_new),
        "top10_old": list(top10_old),
        "n_eval": len(X_eval),
    }
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {RESULT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
