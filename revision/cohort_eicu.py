# Build the eICU-CRD cohort (one row per patient); local tables are loaded twice, hence DISTINCT
import numpy as np
import pandas as pd

from cohort_common import (DATA_DIR, Flow, finalize, harmonize_race, kdigo_creat_stage,
                           rolling_lows, urine_rates, window_last)
from db import query

TREATMENT_COVERAGE_MIN = 0.5   # hospital kept if >= 50% of its ICU stays have treatment records

RRT_TYPES = ["hemodialysis", "c v v h", "c a v h", "sled", "ultrafiltration",
             "treatment of hyperkalemia|dialysis", "treatment of hyperphosphatemia|dialysis"]
RRT_NOT = ["insertion of", "catheter", "shunt", "access surgery", "peritoneal",
           "for chronic renal failure"]
LAB_MAP = {"BUN": "bun", "potassium": "pot", "pH": "ph", "bicarbonate": "bicarb", "lactate": "lactate"}


def is_rrt(s: pd.Series) -> pd.Series:
    s = s.str.lower()
    prefix = s.str.startswith(("renal|dialysis|", "renal|electrolyte correction|",
                               "endocrine|electrolyte correction|"))
    kind = s.apply(lambda x: any(k in x for k in RRT_TYPES))
    bad = s.apply(lambda x: any(k in x for k in RRT_NOT))
    return prefix & kind & ~bad


def main():
    flow = Flow("eICU")
    pat = query("eICU", """
        SELECT DISTINCT p.patientunitstayid AS id, p.patienthealthsystemstayid, p.uniquepid,
               p.hospitalid, h.region, p.age, p.gender, p.ethnicity, p.admissionweight,
               p.unitdischargeoffset, p.unitdischargestatus,
               p.hospitaldischargeoffset, p.hospitaldischargestatus, p.hospitaldischargeyear,
               p.unitvisitnumber
        FROM patient p LEFT JOIN (SELECT DISTINCT hospitalid, region FROM hospital) h
             USING (hospitalid)""").set_index("id")
    flow.add("ICU stays in eICU-CRD", len(pat))
    pat["age_n"] = pd.to_numeric(pat["age"].replace("> 89", "90"), errors="coerce")
    adult = pat[pat["age_n"] >= 18]
    flow.add("Adults (>=18 y)", len(adult))

    # --- KDIGO stage 3 by serum creatinine (same rule as MIMIC-IV) ---
    creat = query("eICU", """SELECT patientunitstayid AS id, greatest(labresultoffset,labresultrevisedoffset) AS off, labresult AS creat
                             FROM lab WHERE labresultrevisedoffset IS NOT NULL AND labname = 'creatinine' AND labresult BETWEEN 0.1 AND 25""")
    creat = creat[creat["id"].isin(adult.index)]
    creat["t"] = creat["off"] / 60.0
    creat = creat.groupby(["id", "t"], as_index=False)["creat"].max()
    d = rolling_lows(creat, "id", "t", "creat")
    d["stage"] = kdigo_creat_stage(d["creat"], d["low_48h"], d["low_7d"])
    icu_out_h = adult["unitdischargeoffset"] / 60.0
    cand = d[(d["stage"] == 3) & (d["t"] >= -6) & (d["t"] <= d["id"].map(icu_out_h))]
    t0 = cand.groupby("id")["t"].min()          # hours since ICU admission
    elig = adult.loc[t0.index].copy()
    elig["T0"] = t0
    flow.add("KDIGO stage 3 (serum creatinine) from 6 h before ICU admission to ICU discharge", len(elig))

    # --- ESRD / chronic dialysis (index stay only) ---
    tx = query("eICU", """
        SELECT DISTINCT patientunitstayid AS id, treatmentoffset AS off, treatmentstring AS s
        FROM treatment
        WHERE treatmentstring ILIKE ANY (ARRAY['%dialysis%', '%hemofiltration%', '%vasopressors%',
              '%ventilation and oxygenation|mechanical ventilation%', '%ventilator weaning%'])""")
    sl = tx["s"].str.lower()
    chronic_tx = tx.loc[sl.str.contains("for chronic renal failure"), "id"]
    dx = query("eICU", """SELECT DISTINCT patientunitstayid AS id FROM diagnosis
                          WHERE icd9code LIKE '%585.6%' OR icd9code LIKE '%N18.6%'""")["id"]
    ph = query("eICU", """SELECT DISTINCT patientunitstayid AS id FROM pasthistory
                          WHERE pasthistorypath ILIKE '%renal failure - hemodialysis%'
                             OR pasthistorypath ILIKE '%renal failure - peritoneal dialysis%'""")["id"]
    esrd_stays = set(chronic_tx) | set(dx) | set(ph)
    elig = elig[~elig.index.isin(esrd_stays)]
    flow.add("Excluding ESRD or chronic dialysis", len(elig),
             "ICD-9/10 585.6/N18.6, past history of dialysis, chronic dialysis")

    # --- hospitals that document treatments (outcome source) ---
    has_tx = set(query("eICU", "SELECT DISTINCT patientunitstayid AS id FROM treatment")["id"])
    cov = pat.assign(has_tx=pat.index.isin(has_tx)).groupby("hospitalid")["has_tx"].mean()
    good_h = set(cov[cov >= TREATMENT_COVERAGE_MIN].index)
    elig = elig[elig["hospitalid"].isin(good_h)]
    flow.add("Hospitals documenting treatments in >=50% of ICU stays", len(elig),
             f"{len(good_h)} of {cov.size} hospitals")

    # --- first eligible ICU stay per patient ---
    same_year = elig.groupby(["uniquepid","hospitaldischargeyear"]).patienthealthsystemstayid.nunique()
    print("Ambiguous patient-years", int((same_year > 1).sum()),flush=True)
    elig = (elig.reset_index()
            .sort_values(["uniquepid", "hospitaldischargeyear", "patienthealthsystemstayid",
                          "unitvisitnumber", "id"])
            .drop_duplicates("uniquepid").set_index("id"))
    flow.add("One eligible ICU stay per patient", len(elig))

    # --- event times (hours relative to T0) ---
    T0 = elig["T0"]
    c = pd.DataFrame(index=elig.index)
    c["pid"] = elig["uniquepid"]
    c["stay_id"] = elig.index
    c["hospitalid"] = elig["hospitalid"]
    c["region"] = elig["region"].fillna("Unknown")
    c["age"] = elig["age_n"]
    c["male"] = (elig["gender"] == "Male").astype(int)
    c["race"] = harmonize_race(elig["ethnicity"])
    w = elig["admissionweight"].where(elig["admissionweight"].between(30, 300))
    c["weight"] = w
    c["weight_t"] = (-T0).where(w.notna())
    c["t_icu_in"] = -T0
    c["t_icu_out"] = elig["unitdischargeoffset"] / 60.0 - T0
    death_off = np.where(elig["unitdischargestatus"] == "Expired", elig["unitdischargeoffset"],
                         np.where(elig["hospitaldischargestatus"] == "Expired",
                                  elig["hospitaldischargeoffset"], np.nan))
    c["t_death"] = pd.Series(death_off, index=elig.index) / 60.0 - T0

    txc = tx[tx["id"].isin(elig.index)]
    first = lambda m: txc[m].groupby("id")["off"].min().reindex(elig.index) / 60.0 - T0
    s = txc["s"].str.lower()
    c["t_rrt"] = first(is_rrt(txc["s"]))
    c["t_pd"] = first(s.str.contains("peritoneal dialysis"))
    c["t_mv"] = first(s.str.contains("mechanical ventilation|ventilator weaning", regex=True))
    inf = query("eICU", """
        SELECT patientunitstayid AS id, MIN(infusionoffset) AS off FROM infusiondrug
        WHERE drugname ILIKE ANY (ARRAY['%norepinephrine%', '%levophed%', '%epinephrine%',
              '%adrenalin%', '%dopamine%', '%phenylephrine%', '%neosynephrine%', '%vasopressin%'])
        GROUP BY 1""").set_index("id")["off"].reindex(elig.index) / 60.0 - T0
    c["t_vaso"] = np.fmin(first(s.str.contains("vasopressors")), inf)
    alt = query("eICU", """
        SELECT patientunitstayid AS id, MIN(intakeoutputoffset) AS off FROM intakeoutput
        WHERE cellpath ILIKE ANY (ARRAY['%dialys%', '%crrt%', '%cvvh%', '%ultrafiltrat%', '%hemofilt%'])
          AND cellvaluenumeric > 0
          AND NOT cellpath ILIKE ANY (ARRAY['%flush%','%catheter%','%access%','%peritoneal%','%line care%'])
        GROUP BY 1""").set_index("id")["off"]
    c["t_rrt_alt"] = alt.reindex(elig.index) / 60.0 - T0

    # --- labs: k1 = last in [T0-48h, T0], k2 = last in (T0, T0+24h] ---
    labs = query("eICU", """SELECT patientunitstayid AS id, labname, greatest(labresultoffset,labresultrevisedoffset) AS off,
                                   labresult AS value
                            FROM lab WHERE labresultrevisedoffset IS NOT NULL AND labname IN ('BUN','potassium','pH','bicarbonate','lactate')
                              AND labresult IS NOT NULL""")
    labs = labs[labs["id"].isin(elig.index)]
    labs["name"] = labs["labname"].map(LAB_MAP)
    cr = creat[creat["id"].isin(elig.index)].rename(columns={"creat": "value"})
    cr = cr.assign(name="creat", off=cr["t"] * 60.0)
    allv = pd.concat([labs[["id", "name", "off", "value"]], cr[["id", "name", "off", "value"]]])
    allv["t"] = allv["off"] / 60.0 - allv["id"].map(T0)
    for name in ["creat", "bun", "pot", "ph", "bicarb", "lactate"]:
        c = c.join(window_last(allv[allv["name"] == name][["id", "t", "value"]], name))

    # --- urine output (urine volumes only; no default weight) ---
    uo = query("eICU", r"""
        SELECT patientunitstayid AS id, intakeoutputoffset AS off, intakeoutputentryoffset AS entry, cellvaluenumeric AS ml
        FROM intakeoutput
        WHERE cellpath ILIKE 'flowsheet|Flowsheet Cell Labels|I&O|Output%'
          AND cellpath ILIKE ANY (ARRAY['%urine%', '%foley%', '%void%', '%nephrostomy%', '%condom%',
                                        '%ureter%', '%suprapubic%', '%straight cath%'])
          AND NOT cellpath ILIKE ANY (ARRAY['%count%', '%occurrence%', '%number of%',
                                            '%unmeasured%', '%stool%'])""")
    uo = uo[uo["id"].isin(elig.index)]
    uo["t"] = uo["off"] / 60.0 - uo["id"].map(T0)
    uo["recorded"] = uo["entry"] / 60.0 - uo["id"].map(T0)
    c = c.join(urine_rates(uo[["id", "t", "ml","recorded"]], c))

    out = finalize(c, "eICU")
    flow.save()
    print("Cohort written", len(out))


if __name__ == "__main__":
    main()
