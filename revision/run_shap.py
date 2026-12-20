# SHAP explanations of the frozen landmark ensemble
import json

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

import common
import model
from cohort_common import DATA_DIR, RESULTS_DIR

N_STEPS = 200


def _sigmoid(u):
    return 1 / (1 + np.exp(-u))


def learner_shap(est, X):
    bagging = est.__class__.__name__ in ("RandomForestClassifier", "ExtraTreesClassifier")
    ex = shap.TreeExplainer(est)
    sv = ex.shap_values(X)
    phi = np.asarray(sv[1] if isinstance(sv, list) else sv)
    if phi.ndim == 3:
        phi = phi[..., 1]
    base = np.asarray(ex.expected_value).reshape(-1)
    base = float(base[1] if base.size == 2 else base[-1])
    native = base + phi.sum(axis=1)
    prob = est.predict_proba(X)[:, 1]
    err = np.max(np.abs((native if bagging else _sigmoid(native)) - prob))
    if bagging:
        return phi, base, err
    ts = (np.arange(N_STEPS) + 0.5) / N_STEPS
    g = base + ts[:, None] * phi.sum(axis=1)[None, :]
    slope = (_sigmoid(g) * (1 - _sigmoid(g))).mean(axis=0)
    return slope[:, None] * phi, float(_sigmoid(base)), err


def ensemble_shap(rrt_model, X):
    st = rrt_model.stack_
    beta = st.final_estimator.coef_.reshape(-1)
    total = np.zeros(X.shape)
    base = float(st.final_estimator.intercept_[0])
    errs = {}
    for b, (name, _), est in zip(beta, st.estimators, st.fitted_estimators_):
        phi, base_p, err = learner_shap(est, X)
        total += b * phi
        base += b * base_p
        errs[name] = float(err)
    meta_lp = st.final_estimator.decision_function(st.base_predict(X))
    recon = float(np.max(np.abs(base + total.sum(axis=1) - meta_lp)))
    return total, base, errs, recon, dict(zip([n for n, _ in st.estimators], beta.tolist()))


def main():
    art = joblib.load(RESULTS_DIR / "frozen" / "landmark" / "model.pkl")
    m, feats = art["model"], art["features"]
    a, b = art["platt"]["intercept"], art["platt"]["slope"]
    d = common.build_design(common.load_cohorts(), "landmark")
    dev = d[d["source"] == "MIMIC-IV"].reset_index(drop=True)
    ext = d[d["source"] == "eICU"].reset_index(drop=True)
    res = {"scale": "meta-learner log-odds (before Platt recalibration)",
           "reference": "tree_path_dependent TreeSHAP (training-data cover of each tree)"}
    imp = {}
    for name, X in [("development", dev[feats]), ("external", ext[feats])]:
        phi, base, errs, recon, beta = ensemble_shap(m, X)
        np.save(DATA_DIR / f"shap_landmark_{name}.npy", phi)
        imp[name] = pd.Series(np.abs(phi).mean(axis=0), index=feats).sort_values(ascending=False)
        res[name] = {"base_value": base, "max_reconstruction_error": recon,
                     "per_learner_treeshap_error": errs, "mean_abs_shap": imp[name].to_dict()}
        res["meta_coefficients"] = beta

    lgbm = model.make_baseline("lgb", feats).fit(dev, dev["y"].to_numpy())
    sv = shap.TreeExplainer(lgbm.est_).shap_values(dev[feats])
    sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
    lgb_imp = pd.Series(np.abs(sv).mean(axis=0), index=feats).sort_values(ascending=False)
    rho = spearmanr(imp["development"].reindex(feats), lgb_imp.reindex(feats)).correlation
    res["lightgbm_exact_treeshap"] = {"mean_abs_shap": lgb_imp.to_dict(), "spearman_with_ensemble": float(rho),
                                      "top10_overlap": len(set(lgb_imp.index[:10]) & set(imp["development"].index[:10]))}

    # Illustrate a score near the median external prediction. No outcome selection.
    p_raw = m.predict(ext)
    i = int(np.argmin(np.abs(p_raw - np.median(p_raw))))
    phi_ext = np.load(DATA_DIR / "shap_landmark_external.npy")
    top = np.argsort(-np.abs(phi_ext[i]))[:10]
    res["example_patient"] = {
        "predicted_raw": float(p_raw[i]),
        "predicted_recalibrated": float(1 / (1 + np.exp(-(a + b * np.log(p_raw[i] / (1 - p_raw[i])))))),
        "base_value": res["external"]["base_value"],
        "contributions": [{"feature": feats[j], 
                           "shap": float(phi_ext[i, j])} for j in top],
        "rest": float(phi_ext[i].sum() - phi_ext[i, top].sum())}
    (RESULTS_DIR / "shap_landmark.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print("reconstruction error:", res["development"]["max_reconstruction_error"], res["external"]["max_reconstruction_error"])
    print("per-learner:", res["development"]["per_learner_treeshap_error"])
    print("top development:", list(imp["development"].index[:10]))
    print("top LightGBM:  ", list(lgb_imp.index[:10]), "rho", round(rho, 3))


if __name__ == "__main__":
    main()
