# Competing-event counts and Fine-Gray input for the development cohort (outcome a1)
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
ROOT = next(q for q in HERE.parents if (q / "scripts" / "fusion_train_validate.py").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
import fusion_train_validate as o  # noqa: E402

mimic, eicu = o.load_and_prepare()
mimic["audit_id"] = mimic["icustay_id"]; mimic["dataset"] = "MIMIC"
eicu["audit_id"] = eicu["patientunitstayid"]; eicu["dataset"] = "eICU"
tr, te, va, ex = o.fuse_and_split(mimic, eicu)
dev = pd.concat([tr, va, te], ignore_index=True)
rm = pd.read_csv(o.MIMIC_PATH, low_memory=False).drop_duplicates("icustay_id").set_index("icustay_id")
re_ = pd.read_csv(o.EICU_PATH, low_memory=False).drop_duplicates("patientunitstayid").set_index("patientunitstayid")

rows = []
for _, r in dev.iterrows():
    is_m = r["dataset"] == "MIMIC"
    raw = rm.loc[r["audit_id"]] if is_m else re_.loc[r["audit_id"]]
    rrt_h = pd.to_numeric(raw.get("aki_to_rrt_hours"), errors="coerce")
    death_h = pd.to_numeric(raw.get("aki_to_death_days"), errors="coerce") * 24
    if is_m:  # ICU discharge after T0 (los_from_aki in MIMIC is hospital discharge, so use icu_outtime)
        los_h = (pd.to_datetime(raw["icu_outtime"], errors="coerce") - pd.to_datetime(raw["charttime.kdigo3"], errors="coerce")).total_seconds() / 3600
    else:
        los_h = (pd.to_numeric(raw["unitdischargeoffset"], errors="coerce") - pd.to_numeric(raw["kdigo3_offset"], errors="coerce")) / 60
    a1 = int(r[o.TARGET])
    if a1 == 1:
        status, t = 1, float(rrt_h)
    else:
        comp = np.nanmin([death_h, los_h]) if not (np.isnan(death_h) and np.isnan(los_h)) else np.nan
        if not np.isnan(comp) and comp <= 24:
            status, t = 2, float(comp)
        else:
            status, t = 0, 24.0
    rows.append(dict(source="MIMIC" if is_m else "eICU", status=status, time_h=max(t, 0.01),
                     d_creat=r.get("creat_k2") - r.get("creat_k1"), d_uo=r.get("uo_k2") - r.get("uo_k1")))
D = pd.DataFrame(rows)
cnt = D.status.value_counts().reindex([1, 2, 0]).fillna(0).astype(int)
n = len(D)
out = {"n": n, "rrt_within_24h": int(cnt[1]), "died_or_discharged_without_rrt_within_24h": int(cnt[2]),
       "neither_by_24h": int(cnt[0]),
       "pct": {k: round(100 * v / n, 1) for k, v in {"rrt": cnt[1], "competing": cnt[2], "neither": cnt[0]}.items()},
       "by_source": D.groupby("source").status.value_counts().unstack(fill_value=0).to_dict(orient="index"),
       "covariates_complete": int(D[["d_creat", "d_uo"]].notna().all(axis=1).sum())}
for c in ("d_creat", "d_uo"):
    D[c + "_z"] = (D[c] - D[c].mean()) / D[c].std()
D[["status", "time_h", "d_creat_z", "d_uo_z"]].to_csv(HERE / "finegray_input_local_only.csv", index=False)
json.dump(out, open(HERE / "competing_counts.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=int)
print(json.dumps(out, indent=2, ensure_ascii=False, default=int))
