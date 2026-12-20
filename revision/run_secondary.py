# Secondary analyses (landmark design unless stated)
import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

import common
import metrics
import model
from cohort_common import DATA_DIR, RESULTS_DIR

DESIGN = "landmark"
FEATS = common.features_for(DESIGN)
PS = model.PS_FEATURES[DESIGN]
BASELINES = ["lr", "lgb", "xgb", "rf", "catboost", "extra_trees", "mlp"]


def stacking(weighted=True, feats=FEATS):
    return lambda: model.RRTModel(feats, [f for f in PS if f in feats] or feats[:3], weighted=weighted)


def baseline(name, feats=FEATS):
    return lambda: model.make_baseline(name, feats)


def develop(factory, dev):
    # OOF predictions, Platt map and Youden threshold on dev; final model refit on all dev
    y = dev["y"].to_numpy()
    oof = model.oof_predict(factory, dev, y)
    return {"oof": oof, "platt": model.fit_platt(y, oof), "thr": model.youden_threshold(y, oof),
            "model": factory().fit(dev, y)}


def assess(y, p, dv):
    s = metrics.summary(y, p, dv["thr"])
    c = metrics.summary(y, dv["platt"](p), dv["platt"](dv["thr"]))
    _, lo, hi = metrics.auc_ci(y, p)
    return {"n": s["n"], "events": s["events"], "auc": s["auc"], "auc_ci": [lo, hi], "auprc": s["auprc"],
            "brier_raw": s["brier"], "brier_cal": c["brier"], "slope_raw": s["cal_slope"],
            "intercept_raw": s["cal_intercept"], "slope_cal": c["cal_slope"], "intercept_cal": c["cal_intercept"],
            "sensitivity": s["sensitivity"], "specificity": s["specificity"], "ppv": s["ppv"], "npv": s["npv"]}


def hospital_calibration(ext, p_cal, min_n=20):
    # Spread of hospital-level calibration-in-the-large among hospitals with >= min_n patients
    g = ext.assign(p=p_cal).groupby("hospitalid").agg(n=("y", "size"), o=("y", "sum"), e=("p", "sum"))
    g = g[g["n"] >= min_n]
    log_oe = np.log((g["o"] + 0.5) / (g["e"] + 0.5))
    return {"hospitals": int(len(g)), "sd_log_oe": float(log_oe.std()),
            "median_abs_log_oe": float(log_oe.abs().median()),
            "median_abs_citl": float(((g["o"] - g["e"]) / g["n"]).abs().median())}


def subgroup_table(df, p_raw, dv, cols):
    out = {}
    for col, groups in cols.items():
        out[col] = {}
        for name, mask in groups(df).items():
            g = df[mask]
            if g["y"].sum() < 5 or (g["y"] == 0).sum() < 5:
                out[col][name] = {"n": int(len(g)), "events": int(g["y"].sum()), "note": "too few events"}
                continue
            out[col][name] = assess(g["y"].to_numpy(), p_raw[mask.to_numpy()], dv)
        aucs = [(v["auc"], ((v["auc_ci"][1] - v["auc_ci"][0]) / 3.92) ** 2) for v in out[col].values() if "auc" in v]
        if len(aucs) == 2:
            z = (aucs[0][0] - aucs[1][0]) / np.sqrt(aucs[0][1] + aucs[1][1])
            out[col]["auc_difference_p"] = float(2 * metrics.stats.norm.sf(abs(z)))
    return out


SUBGROUPS = {
    "age": lambda d: {"<65": d["age"] < 65, ">=65": d["age"] >= 65},
    "sex": lambda d: {"female": d["male"] == 0, "male": d["male"] == 1},
    "race": lambda d: {"White": d["race"] == "White", "Black": d["race"] == "Black",
                       "Other/Unknown": ~d["race"].isin(["White", "Black"])},
    "ventilation": lambda d: {"invasive ventilation": d["mv"] == 1, "no invasive ventilation": d["mv"] == 0},
    "vasopressor": lambda d: {"vasopressor": d["vaso"] == 1, "no vasopressor": d["vaso"] == 0},
}


def top_k_features(d, k=10):
    # Rank pre-specified predictors by median per-hospital availability (no outcome data used)
    base = {f: [f] for f in FEATS}
    for lab in ["creat", "bun", "pot", "ph", "bicarb", "uo"]:
        base[f"{lab}_change"] = [f"{lab}_k1", f"{lab}_k2"]
    base["bun_creat_ratio_k2"] = ["bun_k2", "creat_k2"]
    avail = {}
    for f, parts in base.items():
        ok = d[parts].notna().all(axis=1)
        avail[f] = float(ok.groupby(d["hospitalid"]).mean().median())
    ranked = sorted(avail, key=lambda f: (-avail[f], FEATS.index(f)))
    return ranked[:k], avail


def main():
    d = common.build_design(common.load_cohorts(), DESIGN)
    d["split"] = common.hospital_split(d, frac_holdout=0.5)
    dev = d[d["source"] == "MIMIC-IV"].reset_index(drop=True)
    ext = d[d["source"] == "eICU"].reset_index(drop=True)
    yd, ye = dev["y"].to_numpy(), ext["y"].to_numpy()
    res = {"design": DESIGN}

    # A. stacking (weighted / unweighted) and single-learner baselines, DeLong vs stacking
    fits = {"stacking": develop(stacking(True), dev), "stacking_unweighted": develop(stacking(False), dev)}
    for b in BASELINES:
        fits[b] = develop(baseline(b), dev)
        print("developed", b, flush=True)
    p_ext = {k: v["model"].predict(ext) for k, v in fits.items()}
    res["models"] = {k: {"internal_oof": assess(yd, v["oof"], v), "external": assess(ye, p_ext[k], v)}
                     for k, v in fits.items()}
    res["delong_vs_stacking"] = {
        k: {"internal_oof": metrics.delong(yd, fits["stacking"]["oof"], fits[k]["oof"]),
            "external": metrics.delong(ye, p_ext["stacking"], p_ext[k])}
        for k in fits if k != "stacking"}
    pd.DataFrame({"stay_id": ext["stay_id"], "y": ye, **{f"p_{k}": v for k, v in p_ext.items()}}).to_csv(
        DATA_DIR / "preds_secondary_external.csv", index=False)
    pd.DataFrame({"stay_id": dev["stay_id"], "y": yd, **{f"p_{k}": v["oof"] for k, v in fits.items()}}).to_csv(
        DATA_DIR / "preds_secondary_internal.csv", index=False)

    # B. weighting: hospital-level calibration spread in external hospitals
    res["hospital_calibration"] = {
        k: hospital_calibration(ext, fits[k]["platt"](p_ext[k])) for k in ["stacking", "stacking_unweighted", "lgb"]}

    # C. transport directions and hospital-level split of eICU
    held = d[d["split"] == "holdout"].reset_index(drop=True)
    yh = held["y"].to_numpy()
    eicu_dev = d[(d["source"] == "eICU") & (d["split"] == "dev")].reset_index(drop=True)
    pooled_dev = d[d["split"] == "dev"].reset_index(drop=True)
    eicu_all = ext
    res["hospital_split"] = {
        "holdout_hospitals": int(held["hospitalid"].nunique()),
        "dev_eicu_hospitals": int(eicu_dev["hospitalid"].nunique()),
        "overlap_hospitals": len(set(held["hospitalid"]) & set(pooled_dev["hospitalid"]))}
    for name, dv_df in [("mimic_only", dev), ("pooled_mimic_plus_eicu_dev", pooled_dev),
                        ("eicu_dev_only", eicu_dev)]:
        dv = fits["stacking"] if name == "mimic_only" else develop(stacking(True), dv_df)
        res["hospital_split"][name] = {"development": {"n": int(len(dv_df)), "events": int(dv_df["y"].sum())},
                                       "holdout": assess(yh, dv["model"].predict(held), dv)}
        print("hospital split", name, flush=True)
    dv = develop(stacking(True), eicu_all)
    res["eicu_to_mimic"] = {"development": {"n": int(len(eicu_all)), "events": int(eicu_all["y"].sum())},
                            "internal_oof": assess(ye, dv["oof"], dv), "mimic": assess(yd, dv["model"].predict(dev), dv)}

    # D. top-k most commonly collected predictors
    top, avail = top_k_features(d, k=10)
    dv = develop(stacking(True, top), dev)
    res["top_k"] = {"k": 10, "features": top, "availability": avail,
                    "internal_oof": assess(yd, dv["oof"], dv), "external": assess(ye, dv["model"].predict(ext), dv),
                    "delong_external_vs_full": metrics.delong(ye, p_ext["stacking"], dv["model"].predict(ext))}

    # E. subgroups (internal OOF and external)
    st = fits["stacking"]
    res["subgroups"] = {"internal_oof": subgroup_table(dev, st["oof"], st, SUBGROUPS),
                        "external": subgroup_table(ext, p_ext["stacking"], st, SUBGROUPS)}
    res["external_by_region"] = subgroup_table(
        ext, p_ext["stacking"], st, {"region": lambda x: {r: x["region"] == r for r in sorted(x["region"].unique())}})

    # F. decision curves on recalibrated probabilities
    th = np.round(np.arange(0.05, 0.41, 0.01), 2)
    internal = pd.read_csv(DATA_DIR / "preds_landmark_internal.csv")
    assert np.array_equal(dev["stay_id"].to_numpy(),internal["stay_id"].to_numpy())
    assert np.allclose(internal.p_raw,st["oof"],atol=1e-6)
    res["dca"] = {"internal_oof": metrics.net_benefit(yd, internal.p_cal.to_numpy(), th),
                  "external": metrics.net_benefit(ye, st["platt"](p_ext["stacking"]), th)}

    # G. competing events: patients with complete 48 h follow-up (no death/discharge without RRT)
    keep_d, keep_e = (dev["event_type"].isin(["rrt", "none"])).to_numpy(), (ext["event_type"].isin(["rrt", "none"])).to_numpy()
    res["complete_followup"] = {"internal_oof": assess(yd[keep_d], st["oof"][keep_d], st),
                                "external": assess(ye[keep_e], p_ext["stacking"][keep_e], st)}

    # H. outcome ascertainment: primary vs alternative RRT source (whole cohorts, before design filters)
    coh = common.load_cohorts()
    conc = {}
    for src, g in coh.groupby("source"):
        a, b = g["t_rrt"].notna(), g["t_rrt_alt"].notna()
        both = g[a & b]
        conc[src] = {"n": int(len(g)), "primary_any": int(a.sum()), "alternative_any": int(b.sum()),
                     "both": int((a & b).sum()), "kappa_any_rrt": float(cohen_kappa_score(a, b)),
                     "median_abs_start_diff_h": float((both["t_rrt"] - both["t_rrt_alt"]).abs().median()),
                     "start_within_6h": float(((both["t_rrt"] - both["t_rrt_alt"]).abs() <= 6).mean())}
        dd = d[d["source"] == src]
        y_alt = ((dd["t_rrt_alt"] > 24) & (dd["t_rrt_alt"] <= dd[["t_icu_out","t_death"]].min(axis=1).clip(upper=72))).astype(int)
        conc[src]["landmark_outcome_kappa"] = float(cohen_kappa_score(dd["y"], y_alt))
        conc[src]["landmark_outcome_agreement"] = float((dd["y"] == y_alt).mean())
    res["outcome_concordance"] = conc
    y_alt_ext = ((ext["t_rrt_alt"] > 24) & (ext["t_rrt_alt"] <= ext[["t_icu_out","t_death"]].min(axis=1).clip(upper=72))).astype(int).to_numpy()
    res["external_alt_outcome_auc"] = float(roc_auc_score(y_alt_ext, p_ext["stacking"]))

    # Secondary internal summaries are for discrimination only. Do not
    # export apparent calibration or thresholds for the refitted comparators.
    def discrimination_only(obj, internal=False):
        if not isinstance(obj, dict):
            return obj
        if internal and "auc" in obj:
            return {k:v for k,v in obj.items() if k in ("n","events","auc","auc_ci","auprc")}
        return {k:discrimination_only(v,internal or k=="internal_oof") for k,v in obj.items()}
    res = discrimination_only(res)
    (RESULTS_DIR / f"secondary_{DESIGN}.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    for k, v in res["models"].items():
        print(f"{k:22s} int AUC {v['internal_oof']['auc']:.3f}  ext AUC {v['external']['auc']:.3f}  "
              f"ext Brier cal {v['external']['brier_cal']:.3f}")


if __name__ == "__main__":
    main()
