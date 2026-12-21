# eICU-CRD was split by hospital admission; count patients on both sides and rescore the saved model without them (Section 2.12)
import contextlib, io, json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
ROOT = next(q for q in HERE.parents if (q / "scripts" / "fusion_train_validate.py").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE.parent))
import fusion_train_validate as o  # noqa: E402
import db  # noqa: E402
import __main__
for n in dir(o):
    c = getattr(o, n)
    if isinstance(c, type) and getattr(c, "__module__", "") == o.__name__:
        setattr(__main__, n, c)

ID = "patienthealthsystemstayid"
N_BOOT, SEED = 2000, 42

# Same split and filling as the main analysis; the empty MIMIC column only carries the eICU admission id through the split
with contextlib.redirect_stdout(io.StringIO()):
    m, e = o.load_and_prepare()
    m[ID] = np.nan
    tr, te, va, ex = o.fuse_and_split(m, e)
    tr, te, va, ex, _ = o.leakage_safe_impute(tr, te, va, ex, o.BASE_FEATURES + o.DERIVED_FEATURES + ["ps_k1", "ps_k2"])
ck = joblib.load(ROOT / "scripts" / "fusion_results" / "fusion_stacking.pkl")


def score(d):
    y = pd.to_numeric(d[o.TARGET], errors="coerce").fillna(0).astype(int).values
    X = d[ck["features"]].apply(pd.to_numeric, errors="coerce").fillna(0)
    return y, ck["model"].predict_proba(pd.DataFrame(ck["scaler"].transform(X), columns=ck["features"], index=X.index))[:, 1]


def boot_ci(y, p):
    rng, out = np.random.RandomState(SEED), []
    while len(out) < N_BOOT:
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            out.append(roc_auc_score(y[i], p[i]))
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


# Map admissions to patients (uniquepid) in the eICU database
ids = pd.concat([d[ID] for d in (tr, te, va, ex)]).dropna().astype(int).unique().tolist()
mp = db.query("eICU", f"SELECT DISTINCT {ID}, uniquepid FROM patient WHERE {ID} = ANY(%s)", (ids,))
assert mp[ID].is_unique and len(mp) == len(ids)
pid = dict(zip(mp[ID], mp["uniquepid"]))


def people(d):
    return set(d[ID].dropna().astype(int).map(pid))


dev = people(tr) | people(te) | people(va)
yt, pt = score(te)
yx, px = score(ex)
x_in = ex[ID].astype(int).map(pid).isin(dev).values
t_in = te[ID].notna().values & te[ID].fillna(-1).astype(int).map(pid).isin(people(tr) | people(va)).values

res = {
    "eicu_admissions": len(ids),
    "eicu_patients": len(set(pid.values())),
    "heldout_admissions": int(len(ex)),
    "heldout_patients": len(people(ex)),
    "patients_in_development_and_heldout": len(people(ex) & dev),
    "heldout_admissions_of_those_patients": int(x_in.sum()),
    "heldout_auc_all": float(roc_auc_score(yx, px)),
    "heldout_auc_without_them": float(roc_auc_score(yx[~x_in], px[~x_in])),
    "heldout_auc_without_them_ci95": boot_ci(yx[~x_in], px[~x_in]),
    "heldout_n_events_without_them": [int((~x_in).sum()), int(yx[~x_in].sum())],
    "internal_test_admissions_with_patient_in_train_or_val": int(t_in.sum()),
    "internal_auc_all": float(roc_auc_score(yt, pt)),
    "internal_auc_without_them": float(roc_auc_score(yt[~t_in], pt[~t_in])),
}
(HERE / "eicu_patient_overlap.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
