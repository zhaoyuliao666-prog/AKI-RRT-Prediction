# Primary analysis: develop on MIMIC-IV, freeze, then validate in eICU hospitals
import argparse
import hashlib
import json
from sklearn.model_selection import StratifiedKFold
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

import common
import metrics
import model
from cohort_common import DATA_DIR, RESULTS_DIR

CODE_FILES = ["cohort_common.py", "cohort_mimic.py", "cohort_eicu.py", "common.py", "model.py",
              "metrics.py", "run_main.py", "db.py"]
CI_METRICS = {"auc": lambda y, p: metrics.roc_auc_score(y, p),
              "auprc": lambda y, p: metrics.average_precision_score(y, p),
              "brier": lambda y, p: float(np.mean((p - y) ** 2))}


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def hashes():
    files = {f"data/{n}": DATA_DIR / n for n in ["mimic_cohort.csv", "eicu_cohort.csv"]}
    files.update({f: common.__file__.replace("common.py", f) for f in CODE_FILES})
    return {k: sha256(v) for k, v in files.items()}


def frozen_dir(design):
    d = RESULTS_DIR / "frozen" / design
    d.mkdir(parents=True, exist_ok=True)
    return d


def describe(d, feats):
    # Baseline characteristics: median (IQR) or n (%) and missingness
    out = {"n": int(len(d)), "events": int(d["y"].sum()),
           "hospitals": int(d["hospitalid"].nunique()),
           "event_type": d["event_type"].value_counts().to_dict(),
           "race": d["race"].value_counts().to_dict(),
           "male": int(d["male"].sum()), "mv_n": int(d["mv"].sum()), "vaso_n": int(d["vaso"].sum())}
    for f in [f for f in feats if f not in ("male", "mv", "vaso")] + ["t_rrt"]:
        s = d[f] if f != "t_rrt" else d.loc[d["y"] == 1, "t_rrt"]
        out[f] = {"median": float(s.median()), "q1": float(s.quantile(.25)),
                  "q3": float(s.quantile(.75)), "missing": float(s.isna().mean())}
    return out


def evaluate_set(y, p_raw, p_cal, thr, cal_thr, with_ci=True):
    res = {"raw": metrics.summary(y, p_raw, thr), "calibrated": metrics.summary(y, p_cal, cal_thr)}
    a, lo, hi = metrics.auc_ci(y, p_raw)
    res["auc_delong_ci"] = [lo, hi]
    if with_ci:
        res["bca_ci"] = {k: metrics.bootstrap_ci(y, p_raw, f) for k, f in CI_METRICS.items()}
        res["bca_ci"]["brier_calibrated"] = metrics.bootstrap_ci(y, p_cal, CI_METRICS["brier"])
        for k in ["sensitivity", "specificity", "ppv", "npv"]:
            res["bca_ci"][k] = metrics.bootstrap_ci(
                y, p_raw, lambda a, b, k=k: metrics.threshold_metrics(a, b, thr)[k])
    return res


def fit_stage(design):
    feats = common.features_for(design)
    d = common.build_design(pd.read_csv(DATA_DIR / "mimic_cohort.csv"), design)
    dev = d[d["source"] == "MIMIC-IV"].reset_index(drop=True)
    X, y = dev, dev["y"].to_numpy()
    factory = lambda: model.RRTModel(feats, model.PS_FEATURES[design], weighted=True)
    oof, calibrated, thresholds = [np.zeros(len(y)) for _ in range(3)]
    for i,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=common.SEED).split(X,y)):
        train, target = X.iloc[tr], y[tr]
        scores = model.oof_predict(factory, train, target, n_splits=3)
        mapping = model.fit_platt(target,scores)
        thresholds[te] = model.youden_threshold(target,scores)
        oof[te] = factory().fit(train,target).predict(X.iloc[te])
        calibrated[te] = mapping(oof[te])
        print(design,"outer fold",i+1,"complete",flush=True)
    platt = model.fit_platt(y, oof)
    thr = model.youden_threshold(y, oof)
    final = factory().fit(X, y)
    fd = frozen_dir(design)
    joblib.dump({"model": final, "platt": platt.params, "threshold": thr, "features": feats}, fd / "model.pkl")
    internal_path = DATA_DIR / f"preds_{design}_internal.csv"
    pd.DataFrame({"stay_id": dev["stay_id"], "source": dev["source"], "hospitalid": dev["hospitalid"],
                  "y": y, "event_type": dev["event_type"], "p_raw": oof, "p_cal": calibrated,
                  "fold_threshold":thresholds, "set": "internal_oof"}).to_csv(internal_path,index=False)
    manifest = {"frozen_at": datetime.now(timezone.utc).isoformat(), "design": design,
                "internal_sha256":sha256(internal_path),
                "threshold_raw_scale": thr, "platt": platt.params, "features": feats,
                "development": {"source": "MIMIC-IV", "n": int(len(y)), "events": int(y.sum())},
                "sha256": hashes(), "model_sha256": sha256(fd / "model.pkl")}
    (fd / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[{design}] frozen: threshold={thr:.3f} platt={platt.params} dev n={len(y)} events={y.sum()}")


def evaluate_stage(design):
    fd = frozen_dir(design)
    manifest = json.loads((fd / "manifest.json").read_text(encoding="utf-8"))
    assert sha256(fd / "model.pkl") == manifest["model_sha256"], "frozen model changed"
    assert sha256(DATA_DIR / f"preds_{design}_internal.csv") == manifest["internal_sha256"]
    now = hashes()
    changed = [k for k, v in manifest["sha256"].items() if now.get(k) != v]
    assert not changed, f"data/code changed since freezing: {changed}"
    art = joblib.load(fd / "model.pkl")
    final, thr, feats = art["model"], art["threshold"], art["features"]
    a, b = art["platt"]["intercept"], art["platt"]["slope"]
    cal = lambda q: 1 / (1 + np.exp(-(a + b * np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6))))))

    d = common.build_design(common.load_cohorts(), design)
    dev = d[d["source"] == "MIMIC-IV"].reset_index(drop=True)
    ext = d[d["source"] == "eICU"].reset_index(drop=True)
    internal = pd.read_csv(DATA_DIR / f"preds_{design}_internal.csv")
    p_ext = final.predict(ext)
    pd.DataFrame({"stay_id": ext["stay_id"], "source": ext["source"], "hospitalid": ext["hospitalid"],
                  "region": ext["region"], "y": ext["y"], "event_type": ext["event_type"],
                  "p_raw": p_ext, "p_cal": cal(p_ext), "set": "external"}).to_csv(
        DATA_DIR / f"preds_{design}_external.csv", index=False)

    res = {"design": design, "manifest": {k: manifest[k] for k in ["frozen_at", "threshold_raw_scale", "platt"]},
           "evaluated_at": datetime.now(timezone.utc).isoformat(),
           "cohort": {"development": describe(dev, feats), "external": describe(ext, feats)},
           "internal_oof": evaluate_set(internal["y"], internal["p_raw"], internal["p_cal"], thr, cal(thr)),
           "external": evaluate_set(ext["y"].to_numpy(), p_ext, cal(p_ext), thr, cal(thr)),
           "external_by_region": {}}
    for reg, g in ext.assign(p=p_ext).groupby("region"):
        if g["y"].sum() >= 5 and (g["y"] == 0).sum() >= 5:
            res["external_by_region"][reg] = evaluate_set(g["y"].to_numpy(), g["p"].to_numpy(),
                                                          cal(g["p"].to_numpy()), thr, cal(thr), with_ci=False)
            res["external_by_region"][reg]["hospitals"] = int(g["hospitalid"].nunique())
    # Each outer fold has a separate development-only threshold.
    margin = internal.p_raw.to_numpy()-internal.fold_threshold.to_numpy()
    yi = internal.y.to_numpy()
    ir = res["internal_oof"]
    for scale in ("raw","calibrated"):
        ir[scale].update(metrics.threshold_metrics(yi,margin,0.0))
        ir[scale]["threshold"] = "fold-specific raw score"
    for k in ["sensitivity","specificity","ppv","npv"]:
        ir["bca_ci"][k] = metrics.bootstrap_ci(yi,margin,lambda y,s:metrics.threshold_metrics(y,s,0.0)[k])
    out = RESULTS_DIR / f"main_{design}.json"
    out.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    for k in ["internal_oof", "external"]:
        r = res[k]["raw"]
        print(f"[{design}] {k}: n={r['n']} ev={r['events']} AUC={r['auc']:.3f} {res[k]['auc_delong_ci']} "
              f"Brier raw={r['brier']:.3f} cal={res[k]['calibrated']['brier']:.3f} "
              f"slope raw={r['cal_slope']:.2f} cal={res[k]['calibrated']['cal_slope']:.2f} "
              f"int cal={res[k]['calibrated']['cal_intercept']:.2f} sens={r['sensitivity']:.3f} spec={r['specificity']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="landmark", choices=list(common.DESIGNS))
    ap.add_argument("--stage", default="all", choices=["fit", "evaluate", "all"])
    args = ap.parse_args()
    if args.stage in ("fit", "all"):
        fit_stage(args.design)
    if args.stage in ("evaluate", "all"):
        evaluate_stage(args.design)
