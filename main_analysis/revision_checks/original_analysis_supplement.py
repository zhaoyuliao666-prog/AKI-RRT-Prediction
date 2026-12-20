# Counts and AUCs of the original analysis by source and split (saved model, no retraining)
from pathlib import Path
import contextlib
import io
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score

def _find_root():
    # Project root: the first parent folder that contains scripts/fusion_train_validate.py
    for p in Path(__file__).resolve().parents:
        if (p / "scripts" / "fusion_train_validate.py").exists():
            return p
    raise FileNotFoundError("scripts/fusion_train_validate.py not found above this script")


ROOT = _find_root()                                 # main_analysis/
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fusion_train_validate as old                  # noqa: E402  (original code, read-only)
import db                                           # noqa: E402  (password read from local config)
import joblib                                       # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
RNG = np.random.default_rng(20261219)
B = 2000


def _dt(x):
    return pd.to_datetime(x, format="mixed")


def auc_ci(y, p):
    y, p = np.asarray(y), np.asarray(p)
    est = roc_auc_score(y, p)
    vals = []
    n = len(y)
    for _ in range(B):
        i = RNG.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        vals.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(est), 4), round(float(lo), 4), round(float(hi), 4)]


def cal_slope_intercept(y, p):
    import statsmodels.api as sm
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    slope = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    inter = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return round(float(slope), 3), round(float(inter), 3)


def main():
    OUT.mkdir(exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        m, e = old.load_and_prepare()
        m["audit_id"] = m["icustay_id"] if "icustay_id" in m.columns else np.arange(len(m))
        e["audit_id"] = e["patientunitstayid"]
        tr, te, va, ex = old.fuse_and_split(m, e)
        ex["audit_id"] = ex["patientunitstayid"]
        feats_all = old.BASE_FEATURES + old.DERIVED_FEATURES + ["ps_k1", "ps_k2"]
        tr, te, va, ex, _ = old.leakage_safe_impute(tr, te, va, ex, feats_all)
        old.compute_propensity_scores(tr, te, va, ex)
    import __main__                                  # the model was pickled from the script itself
    for name in dir(old):
        if isinstance(getattr(old, name), type) and getattr(getattr(old, name), "__module__", "") == old.__name__:
            setattr(__main__, name, getattr(old, name))
    ck = joblib.load(ROOT / "scripts" / "fusion_results" / "fusion_stacking.pkl")
    feats, scaler, model, iso = ck["features"], ck["scaler"], ck["model"], ck["calibrator"]

    def score(d):
        X = pd.DataFrame(scaler.transform(d[feats].fillna(0)), columns=feats, index=d.index)
        return model.predict_proba(X)[:, 1]

    splits = {"train": tr, "internal_test": te, "validation": va, "external": ex}
    for k, d in splits.items():
        d["p_raw"] = score(d)
        d["p_cal"] = iso.predict(d["p_raw"])
        if "dataset" not in d.columns:
            d["dataset"] = "eICU"
    res = {"note": "original model rescored; nothing retrained", "features": len(feats)}

    # 1. counts and AUC by source and split
    res["by_split_source"] = {}
    for k, d in splits.items():
        y = d[old.TARGET].astype(int).values
        row = {"all": {"n": int(len(d)), "events": int(y.sum()), "auc": auc_ci(y, d.p_raw)}}
        for s in ["MIMIC", "eICU"]:
            g = d[d.dataset == s]
            if len(g):
                yy = g[old.TARGET].astype(int).values
                row[s] = {"n": int(len(g)), "events": int(yy.sum()), "auc": auc_ci(yy, g.p_raw)}
        res["by_split_source"][k] = row

    # 2. calibration (raw and validation-fitted isotonic) in the two test cohorts
    res["calibration"] = {}
    for k in ["internal_test", "external"]:
        d = splits[k]
        y = d[old.TARGET].astype(int).values
        res["calibration"][k] = {
            "brier_raw": round(float(brier_score_loss(y, d.p_raw)), 3),
            "brier_cal": round(float(brier_score_loss(y, d.p_cal)), 3),
            "brier_constant": round(float(brier_score_loss(y, np.full(len(y), y.mean()))), 3),
            "slope_intercept_raw": cal_slope_intercept(y, d.p_raw),
            "slope_intercept_cal": cal_slope_intercept(y, d.p_cal),
            "ap": round(float(average_precision_score(y, d.p_raw)), 3),
            "prevalence": round(float(y.mean()), 3),
        }

    # 3. eICU hospitals: overlap, and frozen model in held-out hospitals never used in development
    pat = db.query("eICU", "select patientunitstayid, hospitalid from patient")
    hosp = dict(zip(pat.patientunitstayid, pat.hospitalid))
    dev = pd.concat([d[d.dataset == "eICU"] for d in (tr, te, va)])
    dev_sites = {hosp[i] for i in dev.audit_id if i in hosp}
    ex["hospitalid"] = ex.audit_id.map(hosp)
    ext_sites = set(ex.hospitalid.dropna())
    new_site = ex[~ex.hospitalid.isin(dev_sites)]
    yy = new_site[old.TARGET].astype(int).values
    res["hospitals"] = {
        "train": len({hosp[i] for i in tr.loc[tr.dataset == "eICU", "audit_id"] if i in hosp}),
        "internal_test": len({hosp[i] for i in te.loc[te.dataset == "eICU", "audit_id"] if i in hosp}),
        "validation": len({hosp[i] for i in va.loc[va.dataset == "eICU", "audit_id"] if i in hosp}),
        "development": len(dev_sites), "external": len(ext_sites), "shared": len(dev_sites & ext_sites),
        "external_only_sites": {"hospitals": len(ext_sites - dev_sites), "n": int(len(new_site)),
                                "events": int(yy.sum()),
                                "auc": auc_ci(yy, new_site.p_raw) if 0 < yy.sum() < len(yy) else None},
    }
    # per-hospital external AUC spread (hospitals with >=10 events and >=10 non-events)
    aucs = []
    for h, g in ex.groupby("hospitalid"):
        y = g[old.TARGET].astype(int)
        if y.sum() >= 10 and (len(y) - y.sum()) >= 10:
            aucs.append(roc_auc_score(y, g.p_raw))
    res["hospitals"]["external_per_hospital_auc"] = {
        "hospitals": len(aucs), "median": round(float(np.median(aucs)), 3),
        "iqr": [round(float(q), 3) for q in np.percentile(aucs, [25, 75])]} if aucs else None

    # 4. timeline facts in the analysed cohort (all splits)
    raw_m = pd.read_csv(old.MIMIC_PATH, low_memory=False)
    raw_e = pd.read_csv(old.EICU_PATH, low_memory=False).drop_duplicates("patientunitstayid")
    ids_m = set(pd.concat([d.loc[d.dataset == "MIMIC", "audit_id"] for d in (tr, te, va)]))
    ids_e = set(pd.concat([d.loc[d.dataset == "eICU", "audit_id"] for d in (tr, te, va)])) | set(ex.audit_id)
    cm = raw_m[raw_m.icustay_id.isin(ids_m)].drop_duplicates("icustay_id").copy()
    ce = raw_e[raw_e.patientunitstayid.isin(ids_e)].copy()
    tl = {}
    for name, c in [("MIMIC", cm), ("eICU", ce)]:
        h = pd.to_numeric(c.aki_to_rrt_hours, errors="coerce")
        pos = c[c.a1 == 1]
        hp = pd.to_numeric(pos.aki_to_rrt_hours, errors="coerce")
        tl[name] = {
            "n": int(len(c)), "events_a1": int((c.a1 == 1).sum()),
            "a1_equals_rrt_lt_24h": bool(((h < 24).astype(int) == c.a1).all()),
            "events_rrt_hours": {"<=0": int((hp <= 0).sum()), "0-6": int(((hp > 0) & (hp <= 6)).sum()),
                                 "6-12": int(((hp > 6) & (hp <= 12)).sum()),
                                 "12-24": int(((hp > 12) & (hp < 24)).sum())},
            "events_median_hours": round(float(hp.median()), 1),
            "rrt_24_48h_counted_as_nonevent": int(((h >= 24) & (h < 48)).sum()),
        }
    if "aki_stage_crrt" in cm.columns:
        pos = cm[cm.a1 == 1]
        by_rrt = (pd.to_numeric(pos.aki_stage_crrt, errors="coerce") >= 3) & \
                 (pd.to_numeric(pos.aki_stage_creat, errors="coerce").fillna(0) < 3) & \
                 (pd.to_numeric(pos.aki_stage_uo, errors="coerce").fillna(0) < 3)
        tl["MIMIC"]["events_stage3_by_rrt_only"] = int(by_rrt.sum())
    # deaths / ICU discharge within 24 h without RRT
    neg = cm[cm.a1 == 0]
    t0 = _dt(neg["charttime.kdigo3"])
    out = (_dt(neg.icu_outtime) - t0).dt.total_seconds() / 3600
    tl["MIMIC"]["nonevents_died_within_24h"] = int((pd.to_numeric(neg.aki_to_death_days, errors="coerce") < 1).sum())
    tl["MIMIC"]["nonevents_icu_discharge_within_24h"] = int(((out >= 0) & (out < 24)).sum())
    neg = ce[ce.a1 == 0]
    out = (pd.to_numeric(neg.unitdischargeoffset, errors="coerce") - pd.to_numeric(neg.kdigo3_offset, errors="coerce")) / 60
    tl["eICU"]["nonevents_died_within_24h"] = int((pd.to_numeric(neg.aki_to_death_days, errors="coerce") < 1).sum())
    tl["eICU"]["nonevents_icu_discharge_within_24h"] = int(((out >= 0) & (out < 24)).sum())

    # 5. creatinine / BUN recorded after RRT start inside the k2 window (T0, T0 + 24 h)
    pos = cm[cm.a1 == 1].copy()
    hadm = ",".join(str(int(x)) for x in pos.hadm_id.dropna().unique())
    lab = db.query("MIMIC", f"select hadm_id, itemid, charttime from mimiciv_hosp.labevents "
                            f"where itemid in (50912, 51006) and hadm_id in ({hadm})")
    lab = lab.merge(pos[["hadm_id", "charttime.kdigo3", "charttime.rrt"]], on="hadm_id")
    t0 = _dt(lab["charttime.kdigo3"]); trrt = _dt(lab["charttime.rrt"])
    ct = _dt(lab.charttime)
    in_k2 = (ct > t0) & (ct < t0 + pd.Timedelta(hours=24))
    after = in_k2 & (ct > trrt)
    tl["MIMIC"]["events_with_creat_or_bun_after_rrt_in_k2"] = int(lab.loc[after, "hadm_id"].nunique())
    tl["MIMIC"]["events_with_any_creat_or_bun_in_k2"] = int(lab.loc[in_k2, "hadm_id"].nunique())
    pos = ce[ce.a1 == 1].copy()
    ids = ",".join(str(int(x)) for x in pos.patientunitstayid.unique())
    lab = db.query("eICU", f"select patientunitstayid, labname, labresultoffset from lab "
                           f"where labname in ('creatinine','BUN') and patientunitstayid in ({ids})")
    lab = lab.merge(pos[["patientunitstayid", "kdigo3_offset", "rrt_offset"]], on="patientunitstayid")
    off = lab.labresultoffset; t0 = pd.to_numeric(lab.kdigo3_offset); trrt = pd.to_numeric(lab.rrt_offset)
    in_k2 = (off > t0) & (off < t0 + 1440)
    after = in_k2 & (off > trrt)
    tl["eICU"]["events_with_creat_or_bun_after_rrt_in_k2"] = int(lab.loc[after, "patientunitstayid"].nunique())
    tl["eICU"]["events_with_any_creat_or_bun_in_k2"] = int(lab.loc[in_k2, "patientunitstayid"].nunique())
    tl["eICU"]["offset_check_hours"] = bool(np.allclose(
        (pd.to_numeric(pos.rrt_offset) - pd.to_numeric(pos.kdigo3_offset)) / 60,
        pd.to_numeric(pos.aki_to_rrt_hours), atol=0.05, equal_nan=True))
    res["timeline"] = tl

    (OUT / "original_extra_metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
