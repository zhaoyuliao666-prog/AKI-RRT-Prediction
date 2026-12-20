# Re-score the saved model without the eICU ESRD patients missed by the original exclusion
from pathlib import Path
import contextlib
import io
import json
import os
import re
import sys

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import original_analysis_supplement as sup           # noqa: E402  (same pipeline, same model)

ROOT = sup.ROOT
old, db = sup.old, sup.db


def _password(cfg):
    m = re.search(r'password\s*=\s*"([^"]*)"', (ROOT / cfg).read_text(encoding="utf-8"), re.I)
    if m:  # otherwise PGPASSWORD from the environment is used
        os.environ["PGPASSWORD"] = m.group(1)


def main():
    _password("2_eicu_preprocessing/config/db_config.R")
    with contextlib.redirect_stdout(io.StringIO()):
        m, e = old.load_and_prepare()
        m["audit_id"] = m["icustay_id"] if "icustay_id" in m.columns else np.arange(len(m))
        e["audit_id"] = e["patientunitstayid"]
        tr, te, va, ex = old.fuse_and_split(m, e)
        ex["audit_id"] = ex["patientunitstayid"]
        feats_all = old.BASE_FEATURES + old.DERIVED_FEATURES + ["ps_k1", "ps_k2"]
        tr, te, va, ex, _ = old.leakage_safe_impute(tr, te, va, ex, feats_all)
        old.compute_propensity_scores(tr, te, va, ex)
    import __main__
    for name in dir(old):
        if isinstance(getattr(old, name), type) and getattr(getattr(old, name), "__module__", "") == old.__name__:
            setattr(__main__, name, getattr(old, name))
    import joblib
    ck = joblib.load(ROOT / "scripts" / "fusion_results" / "fusion_stacking.pkl")
    feats, scaler, model = ck["features"], ck["scaler"], ck["model"]

    def score(d):
        X = pd.DataFrame(scaler.transform(d[feats].fillna(0)), columns=feats, index=d.index)
        return model.predict_proba(X)[:, 1]

    res = {"note": "original model rescored; nothing retrained; sensitivity analyses only"}

    # eICU ESRD / CKD codes as recorded (any diagnosis row of the stay)
    dx = db.query("eICU", "select distinct patientunitstayid, icd9code from diagnosis "
                          "where icd9code like '%585.%' or icd9code like '%N18.%'")
    has = lambda pat: set(dx.loc[dx.icd9code.str.contains(pat, regex=True, na=False), "patientunitstayid"])
    esrd = has(r"585\.6|N18\.6")
    intended = has(r"585\.6|585\.9|N18\.6|N18\.9")    # the codes the script meant to exclude
    res["eicu_exact_match_rows_5856_5859"] = int(db.query(
        "eICU", "select count(*) n from diagnosis where icd9code in ('5856','5859')").n[0])

    splits = {"train": tr, "internal_test": te, "validation": va, "external": ex}
    res["eicu_esrd"] = {}
    for k, d in splits.items():
        g = d[d.dataset == "eICU"] if "dataset" in d.columns else d
        ids = g.audit_id.astype("int64")
        y = g[old.TARGET].astype(int).values
        p = score(g)
        row = {"n": int(len(g)), "events": int(y.sum()),
               "esrd_585.6_N18.6": int(ids.isin(esrd).sum()),
               "intended_585.6_585.9": int(ids.isin(intended).sum()),
               "events_in_esrd": int(y[ids.isin(esrd).values].sum())}
        if k in ("internal_test", "external"):
            row["auc_all"] = sup.auc_ci(y, p)
            keep = ~ids.isin(esrd).values
            row["auc_excl_esrd"] = sup.auc_ci(y[keep], p[keep])
            keep2 = ~ids.isin(intended).values
            row["auc_excl_intended"] = sup.auc_ci(y[keep2], p[keep2])
            row["n_excl_esrd"], row["events_excl_esrd"] = int(keep.sum()), int(y[keep].sum())
        res["eicu_esrd"][k] = row

    # inclusion criterion as implemented
    _password("1_mimic_preprocessing/config/db_config.R")
    mm = pd.read_csv(old.MIMIC_PATH, usecols=["icustay_id"])
    mids = ",".join(str(int(i)) for i in mm.icustay_id.unique())
    vs = db.query("MIMIC", f"select ventilation_status, count(distinct stay_id) n from mimiciv_derived.ventilation "
                           f"where stay_id in ({mids}) group by 1")
    inv_or_vaso = db.query("MIMIC", f"select count(distinct stay_id) n from (select stay_id from mimiciv_derived.ventilation "
                                    f"where stay_id in ({mids}) and ventilation_status in ('InvasiveVent','Tracheostomy') "
                                    f"union select stay_id from mimiciv_derived.vasoactive_agent where stay_id in ({mids})) x").n[0]
    res["mimic_inclusion"] = {"n": int(len(mm)),
                              "ventilation_status_stays": dict(zip(vs.ventilation_status, vs.n.astype(int))),
                              "invasive_or_vasoactive": int(inv_or_vaso)}
    _password("2_eicu_preprocessing/config/db_config.R")
    eids = ",".join(str(int(i)) for i in e.patientunitstayid.unique())
    vaso = db.query("eICU", f"select count(distinct patientunitstayid) n from medication where patientunitstayid in ({eids}) "
                            "and lower(drugname) ~ 'norepinephrine|levophed|epinephrine|adrenalin|dopamine|vasopressin|dobutamine|phenylephrine|milrinone'").n[0]
    res["eicu_inclusion"] = {"n": int(e.patientunitstayid.nunique()), "vasoactive_medication": int(vaso)}

    # eICU outcome: which treatment strings defined the first RRT event (a1 = 1)
    raw = pd.read_csv(old.EICU_PATH, usecols=["patientunitstayid", "a1", "kdigo3_offset"]).drop_duplicates("patientunitstayid")
    pos = raw[raw.a1 == 1]
    pids = ",".join(str(int(i)) for i in pos.patientunitstayid)
    t = db.query("eICU", f"select patientunitstayid, treatmentoffset, treatmentstring from treatment where patientunitstayid in ({pids}) "
                         "and (lower(treatmentstring) like '%dialysis%' or lower(treatmentstring) like '%hemofiltration%' "
                         "or lower(treatmentstring) like '%crrt%' or lower(treatmentstring) like '%cvvh%' "
                         "or lower(treatmentstring) like '%renal replacement%')")
    t = t.merge(pos[["patientunitstayid", "kdigo3_offset"]], on="patientunitstayid")
    t = t[t.treatmentoffset >= t.kdigo3_offset].sort_values(["patientunitstayid", "treatmentoffset"]).groupby("patientunitstayid").head(1)
    low = t.treatmentstring.str.lower()
    res["eicu_outcome_first_string"] = {
        "events": int(len(pos)), "matched": int(len(t)),
        "catheter_shunt_or_access": int(low.str.contains("catheter|shunt|access").sum()),
        "for_chronic_renal_failure": int(low.str.contains("chronic renal failure").sum()),
        "peritoneal": int(low.str.contains("peritoneal").sum()),
    }

    out = TOOLS / "results" / "original_cohort_checks.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
