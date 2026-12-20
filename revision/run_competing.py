# Competing events after the landmark: cumulative incidence by risk tertile and Fine-Gray model
import json

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

import common
from cohort_common import DATA_DIR, LANDMARK_H, RESULTS_DIR

H = common.HORIZON_H


def first_event_time(d):
    t = np.fmin(np.fmin(d["t_rrt"].fillna(np.inf), d["t_death"].fillna(np.inf)), d["t_icu_out"]) - LANDMARK_H
    return np.where(d["event_type"] == "none", H, np.minimum(t, H))


def analyse(d, cuts):
    d = d.copy()
    d["time"] = first_event_time(d)
    d["tertile"] = np.digitize(d["p_cal"], cuts) + 1
    grid = np.arange(0, H + 1, 2.0)
    cif = {}
    for k, g in d.groupby("tertile"):
        cif[int(k)] = {"n": int(len(g)), "mean_predicted": float(g["p_cal"].mean()),
                       **{ev: [float(((g["event_type"] == ev) & (g["time"] <= t)).mean()) for t in grid]
                          for ev in ["rrt", "death", "discharge"]}}
    lp = np.log(d["p_cal"] / (1 - d["p_cal"]))
    x = ((lp - lp.mean()) / lp.std()).to_numpy()[:, None]
    fg_time = np.where(d["event_type"] == "rrt", d["time"], H)
    fit = PHReg(fg_time, x, status=(d["event_type"] == "rrt").astype(int).to_numpy(), ties="efron").fit()
    beta, se = float(fit.params[0]), float(fit.bse[0])
    return {"grid_hours": grid.tolist(), "cif_by_tertile": cif,
            "fine_gray_shr_per_sd_logit": [float(np.exp(beta)), float(np.exp(beta - 1.96 * se)), float(np.exp(beta + 1.96 * se))],
            "event_counts": d["event_type"].value_counts().to_dict()}


def main():
    d = common.build_design(common.load_cohorts(), "landmark")
    cols = ["stay_id", "source", "t_rrt", "t_death", "t_icu_out", "event_type"]
    internal = pd.read_csv(DATA_DIR / "preds_landmark_internal.csv")[["stay_id","source","p_cal"]].merge(d[cols], on=["stay_id","source"],validate="1:1")
    external = pd.read_csv(DATA_DIR / "preds_landmark_external.csv")[["stay_id","source","p_cal"]].merge(d[cols], on=["stay_id","source"],validate="1:1")
    cuts = np.quantile(internal["p_cal"], [1 / 3, 2 / 3])
    res = {"tertile_cutpoints_development": cuts.tolist(),
           "internal_oof": analyse(internal, cuts), "external": analyse(external, cuts)}
    (RESULTS_DIR / "competing_landmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k in ["internal_oof", "external"]:
        r = res[k]
        print(k, "SHR", [round(v, 2) for v in r["fine_gray_shr_per_sd_logit"]],
              {t: round(v["rrt"][-1], 3) for t, v in r["cif_by_tertile"].items()},
              {t: round(v["death"][-1], 3) for t, v in r["cif_by_tertile"].items()})


if __name__ == "__main__":
    main()
