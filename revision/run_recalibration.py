# Add-ons on the frozen external predictions: outcome-source check and local recalibration
import json

import numpy as np
import pandas as pd

import common
import metrics
import model
from cohort_common import DATA_DIR, RESULTS_DIR


def main():
    man = json.loads((RESULTS_DIR / "frozen" / "landmark" / "manifest.json").read_text(encoding="utf-8"))
    thr = man["threshold_raw_scale"]
    a, b = man["platt"]["intercept"], man["platt"]["slope"]
    dev_cal = lambda q: 1 / (1 + np.exp(-(a + b * np.log(q / (1 - q)))))
    d = common.build_design(common.load_cohorts(), "landmark")
    d["split"] = common.hospital_split(d, frac_holdout=0.5)
    ext = d[d["source"] == "eICU"].reset_index(drop=True)
    pr = pd.read_csv(DATA_DIR / "preds_landmark_external.csv")
    ext = ext.merge(pr[["stay_id", "p_raw"]], on="stay_id", validate="1:1")
    res = {}

    u = ext[~(ext["t_rrt_alt"] <= 24)].copy()
    u["y_union"] = (u["y"].astype(bool) | ((u["t_rrt_alt"] > 24) & (u["t_rrt_alt"] <= u[["t_death","t_icu_out"]].min(axis=1).clip(upper=72)))).astype(int)
    s = metrics.summary(u["y_union"], u["p_raw"], thr)
    res["union_outcome"] = {"n": s["n"], "events": s["events"], "auc": s["auc"],
                            "auc_ci": list(metrics.auc_ci(u["y_union"], u["p_raw"])[1:])}

    fit = ext[ext["split"] == "dev"]; test = ext[ext["split"] == "holdout"]
    local = model.fit_platt(fit["y"].to_numpy(), fit["p_raw"].to_numpy())
    yt, pt = test["y"].to_numpy(), test["p_raw"].to_numpy()
    res["local_recalibration"] = {
        "fit_hospitals": int(fit["hospitalid"].nunique()), "test_hospitals": int(test["hospitalid"].nunique()),
        "test_n": int(len(test)), "test_events": int(yt.sum()), "local_params": local.params}
    for name, p in [("development_platt", dev_cal(pt)), ("local_platt", local(pt))]:
        m = metrics.summary(yt, p, thr)
        res["local_recalibration"][name] = {k: m[k] for k in ["brier", "cal_slope", "cal_intercept", "oe_ratio"]}
    (RESULTS_DIR / "recalibration_landmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
