# Build the MIMIC-IV cohort (one row per patient)
import os

import numpy as np
import pandas as pd

from cohort_common import Flow, finalize, harmonize_race, urine_rates, window_last
from db import query

PRESSOR_COLS = ["norepinephrine", "epinephrine", "dopamine", "phenylephrine", "vasopressin"]
RRT_PROC_ITEMS = (225441, 225802, 225803, 225809, 225955)   # HD, CRRT, CVVHD, CVVHDF, SCUF
PD_ITEM = 225805
# mimic-code urine_output items (227488 = GU irrigant volume in, subtracted)
URINE_ITEMS = (226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558,
               227488, 227489)


def hours(a: pd.Series, b: pd.Series) -> pd.Series:
    return (pd.to_datetime(a) - pd.to_datetime(b)).dt.total_seconds() / 3600.0


def main():
    flow = Flow("MIMIC-IV")
    st = query("MIMIC", """
        SELECT i.subject_id, i.hadm_id, i.stay_id, i.gender, i.admission_age, i.race,
               i.icu_intime, i.icu_outtime, i.hospital_expire_flag, i.dischtime, i.dod,
               a.deathtime
        FROM mimiciv_derived.icustay_detail i
        JOIN mimiciv_hosp.admissions a USING (hadm_id)""").set_index("stay_id")
    flow.add("ICU stays in MIMIC-IV", len(st))
    st = st[st["admission_age"] >= 18]
    flow.add("Adults (>=18 y)", len(st))

    # Use the first available result, not the specimen time. A single draw
    # cannot enter the rolling baseline before its result is recorded.
    t0 = query("MIMIC", """
      WITH c AS (
        SELECT i.stay_id, i.intime, i.outtime, greatest(l.charttime,l.storetime) AS t,
               max(l.valuenum) AS cr
        FROM mimiciv_hosp.labevents l JOIN mimiciv_icu.icustays i USING(subject_id)
        WHERE l.itemid=50912 AND l.valuenum BETWEEN 0.1 AND 25 AND l.storetime IS NOT NULL
          AND l.charttime IS NOT NULL AND greatest(l.charttime,l.storetime)
          BETWEEN i.intime - interval '174 hours' AND i.outtime
        GROUP BY 1,2,3,4
      ), b AS (
        SELECT *, min(cr) OVER (PARTITION BY stay_id ORDER BY t RANGE BETWEEN
        interval '48 hours' PRECEDING AND CURRENT ROW) AS low48,
        min(cr) OVER (PARTITION BY stay_id ORDER BY t RANGE BETWEEN
        interval '7 days' PRECEDING AND CURRENT ROW) AS low7 FROM c
      )
      SELECT stay_id, min(t) AS t0 FROM b WHERE t >= intime - interval '6 hours'
      AND (cr >= 3*low7 OR (cr >= 4 AND (low48 <= 3.7 OR cr >= 1.5*low7)))
      GROUP BY 1""").set_index("stay_id")["t0"]
    elig = st.loc[st.index.intersection(t0.index)].copy()
    elig["T0"] = pd.to_datetime(t0.reindex(elig.index))
    flow.add("KDIGO stage 3 (serum creatinine) from 6 h before ICU admission to ICU discharge", len(elig))

    esrd = query("MIMIC", """SELECT DISTINCT d.subject_id, d.hadm_id, a.dischtime
          FROM mimiciv_hosp.diagnoses_icd d JOIN mimiciv_hosp.admissions a USING(hadm_id)
          WHERE d.icd_code IN ('5856','N186','Z992','V4511')""")
    links = elig.reset_index().merge(esrd, on="subject_id",suffixes=("","_dx"))
    exclude = links[(links.hadm_id == links.hadm_id_dx) | (links.dischtime_dx <= links.T0)]
    elig = elig[~elig.index.isin(exclude.stay_id)]
    flow.add("Excluding ESRD or dialysis dependence", len(elig),
             "Index or earlier admission codes")

    elig = elig.reset_index().sort_values(["icu_intime","stay_id"]).set_index("stay_id").reset_index().drop_duplicates("subject_id").set_index("stay_id")
    flow.add("First eligible ICU stay per patient", len(elig))

    ids = [int(x) for x in elig.index]
    T0 = elig["T0"]
    c = pd.DataFrame(index=elig.index)
    c["pid"] = elig["subject_id"]
    c["stay_id"] = elig.index
    c["hospitalid"] = 0
    c["region"] = "Northeast"
    c["age"] = elig["admission_age"]
    c["male"] = (elig["gender"] == "M").astype(int)
    c["race"] = harmonize_race(elig["race"])
    c["t_icu_in"] = hours(elig["icu_intime"], T0)
    c["t_icu_out"] = hours(elig["icu_outtime"], T0)
    death = pd.to_datetime(elig["deathtime"])
    death = death.fillna(pd.to_datetime(elig["dischtime"]).where(elig["hospital_expire_flag"] == 1))
    # out-of-hospital deaths: date only -> midday, never before hospital discharge
    dod = np.maximum(pd.to_datetime(elig["dod"]) + pd.Timedelta(hours=12), pd.to_datetime(elig["dischtime"]))
    death = death.fillna(dod)
    c["t_death"] = hours(death, T0)

    def first_time(sql: str) -> pd.Series:
        s = query("MIMIC", sql, (ids,)).set_index("stay_id")["t"]
        return hours(s.reindex(elig.index), T0)

    c["t_rrt"] = first_time("""SELECT stay_id, MIN(charttime) AS t FROM mimiciv_derived.rrt
        WHERE dialysis_active = 1 AND COALESCE(dialysis_type, '') <> 'Peritoneal'
          AND stay_id = ANY(%s) GROUP BY 1""")
    c["t_rrt_alt"] = first_time(f"""SELECT stay_id, MIN(starttime) AS t FROM mimiciv_icu.procedureevents
        WHERE itemid IN {RRT_PROC_ITEMS} AND stay_id = ANY(%s) GROUP BY 1""")
    c["t_pd"] = first_time(f"""SELECT stay_id, MIN(starttime) AS t FROM mimiciv_icu.procedureevents WHERE itemid={PD_ITEM} AND stay_id=ANY(%s) GROUP BY 1""")
    c["t_mv"] = first_time("""SELECT stay_id, MIN(starttime) AS t FROM mimiciv_derived.ventilation
        WHERE ventilation_status IN ('InvasiveVent', 'Tracheostomy') AND stay_id = ANY(%s) GROUP BY 1""")
    any_pressor = " OR ".join(f"{p} IS NOT NULL" for p in PRESSOR_COLS)
    c["t_vaso"] = first_time(f"""SELECT stay_id, MIN(starttime) AS t FROM mimiciv_derived.vasoactive_agent
        WHERE ({any_pressor}) AND stay_id = ANY(%s) GROUP BY 1""")

    # Admission/daily weights must have both a measurement and a record time.
    wd = query("MIMIC", """SELECT stay_id, greatest(charttime,storetime) AS t, valuenum AS weight
        FROM mimiciv_icu.chartevents WHERE stay_id = ANY(%s) AND itemid IN (226512,224639)
        AND charttime IS NOT NULL AND storetime IS NOT NULL AND valuenum BETWEEN 30 AND 300""", (ids,))
    wd["weight_t"] = hours(wd["t"], wd["stay_id"].map(T0))
    wd = wd[wd.weight_t <= 24].sort_values(["stay_id","weight_t","weight"])
    wd = wd.drop_duplicates("stay_id").set_index("stay_id")
    c = c.join(wd[["weight","weight_t"]])

    mapping = {50912:"creat",51006:"bun",50971:"pot",50882:"bicarb",50820:"ph",50813:"lactate"}
    labs = query("MIMIC", """SELECT subject_id, greatest(charttime,storetime) AS tm,
            itemid, valuenum AS value FROM mimiciv_hosp.labevents
            WHERE subject_id=ANY(%s) AND itemid=ANY(%s) AND valuenum IS NOT NULL
            AND charttime IS NOT NULL AND storetime IS NOT NULL""",
            (elig.subject_id.astype(int).tolist(), list(mapping)))
    labs = labs.merge(elig.reset_index()[["stay_id","subject_id","T0"]],on="subject_id")
    labs["t"] = hours(labs.tm,labs.T0)
    labs = labs[labs.t.between(-48,24)].rename(columns={"stay_id":"id"})
    for item,name in mapping.items():
        c = c.join(window_last(labs.loc[labs.itemid==item,["id","t","value"]],name))

    # Urine output (mimic-code item list); MIMIC_OUTPUTEVENTS_ITEMID2=1 reads the raw copy whose
    # "itemid2" column holds the item id, as in the local database used for the results
    if os.environ.get("MIMIC_OUTPUTEVENTS_ITEMID2") == "1":
        uo_sql = f"""SELECT stay_id::bigint AS id, charttime::timestamp AS charttime, storetime::timestamp AS recorded,
                            CASE WHEN itemid2 = '227488' AND value::float > 0 THEN -value::float
                                 ELSE value::float END AS ml
                     FROM mimic_icu.outputevents
                     WHERE itemid2 IN {tuple(str(i) for i in URINE_ITEMS)}
                       AND stay_id::bigint = ANY(%s)"""
    else:
        uo_sql = f"""SELECT stay_id AS id, charttime, storetime AS recorded,
                            CASE WHEN itemid = 227488 AND value > 0 THEN -value ELSE value END AS ml
                     FROM mimiciv_icu.outputevents
                     WHERE itemid IN {URINE_ITEMS} AND stay_id = ANY(%s)"""
    uo = query("MIMIC", uo_sql, (ids,))
    uo = uo.groupby(["id", "charttime","recorded"], as_index=False)["ml"].sum()
    uo["t"] = hours(uo["charttime"], uo["id"].map(T0))
    uo["recorded"] = hours(uo["recorded"], uo["id"].map(T0))
    c = c.join(urine_rates(uo[["id", "t", "ml","recorded"]], c))

    out = finalize(c.reset_index(drop=True), "MIMIC-IV")
    flow.save()
    print("Cohort written", len(out))


if __name__ == "__main__":
    main()
