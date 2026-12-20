# Case-mix and documentation shift between MIMIC-IV and eICU-CRD
import json

import numpy as np
from sklearn.metrics import roc_auc_score

import common
from cohort_common import RESULTS_DIR


def univariate_auc(y, x):
    ok = ~np.isnan(x)
    if ok.sum() < 30 or y[ok].min() == y[ok].max():
        return None
    a = roc_auc_score(y[ok], x[ok])
    return float(max(a, 1 - a))


def main():
    d = common.build_design(common.load_cohorts(), "landmark")
    out = {}
    for src, g in d.groupby("source"):
        y = g["y"].to_numpy()
        out[src] = {f: {"missing": float(g[f].isna().mean()),
                        "auc": univariate_auc(y, g[f].to_numpy(float))} for f in common.FEATURES}
    feats = [f for f in common.FEATURES if out["MIMIC-IV"][f]["auc"] and out["eICU"][f]["auc"]]
    weaker = sum(out["eICU"][f]["auc"] < out["MIMIC-IV"][f]["auc"] for f in feats)
    out["summary"] = {"features_compared": len(feats), "weaker_in_eicu": int(weaker)}
    (RESULTS_DIR / "shift_landmark.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for f in feats:
        m, e = out["MIMIC-IV"][f], out["eICU"][f]
        print(f"{f:20s} AUC {m['auc']:.3f} vs {e['auc']:.3f}   missing {m['missing']:.2f} vs {e['missing']:.2f}")
    print(out["summary"])


if __name__ == "__main__":
    main()
