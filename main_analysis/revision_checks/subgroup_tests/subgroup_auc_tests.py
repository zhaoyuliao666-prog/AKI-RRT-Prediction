# Subgroup AUCs and stratified bootstrap tests of AUC differences (Section 3.7)
import contextlib, io, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
ROOT = next(q for q in HERE.parents if (q / "scripts" / "fusion_train_validate.py").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
import fusion_train_validate as o  # noqa: E402
import __main__
for n in dir(o):
    c = getattr(o, n)
    if isinstance(c, type) and getattr(c, "__module__", "") == o.__name__:
        setattr(__main__, n, c)

N_BOOT, SEED = 2000, 42


def boot_diff(y_a, p_a, y_b, p_b):
    # Resample each subgroup on its own; two-sided p = 2 * min(P(diff <= 0), P(diff >= 0)); percentile 95% CI
    rng = np.random.RandomState(SEED)
    diffs, i = np.empty(N_BOOT), 0
    while i < N_BOOT:
        ia = rng.randint(0, len(y_a), len(y_a))
        ib = rng.randint(0, len(y_b), len(y_b))
        if len(np.unique(y_a[ia])) < 2 or len(np.unique(y_b[ib])) < 2:
            continue  # both classes are needed for an AUC
        diffs[i] = roc_auc_score(y_a[ia], p_a[ia]) - roc_auc_score(y_b[ib], p_b[ib])
        i += 1
    p = min(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)), 1.0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return p, lo, hi


# Same split and filling as the main analysis; the saved model is rescored, not retrained
with contextlib.redirect_stdout(io.StringIO()):
    m, e = o.load_and_prepare()
    tr, te, va, ex = o.fuse_and_split(m, e)
    tr, te, va, ex, _ = o.leakage_safe_impute(tr, te, va, ex, o.BASE_FEATURES + o.DERIVED_FEATURES + ["ps_k1", "ps_k2"])
ck = joblib.load(ROOT / "scripts" / "fusion_results" / "fusion_stacking.pkl")

rows = []
for name, d in [("Internal", te), ("External", ex)]:
    y = pd.to_numeric(d[o.TARGET], errors="coerce").fillna(0).astype(int).values
    X = d[ck["features"]].apply(pd.to_numeric, errors="coerce").fillna(0)
    p = ck["model"].predict_proba(pd.DataFrame(ck["scaler"].transform(X), columns=ck["features"], index=X.index))[:, 1]
    age = pd.to_numeric(d["admission_age"], errors="coerce")
    g = d["gender"]
    sex = g.map({"M": 1, "Male": 1, "F": 0, "Female": 0}) if g.dtype == object else g
    sofa = pd.to_numeric(d["sofa_24hours"], errors="coerce")
    pairs = [("Age <65 vs >=65", age < 65, age >= 65),
             ("Female vs Male", sex == 0, sex == 1),
             ("SOFA <5 vs >=10", sofa < 5, sofa >= 10),
             ("SOFA <5 vs 5-9", sofa < 5, (sofa >= 5) & (sofa < 10)),
             ("SOFA 5-9 vs >=10", (sofa >= 5) & (sofa < 10), sofa >= 10)]
    for label, a, b in pairs:
        a, b = a.fillna(False).values.astype(bool), b.fillna(False).values.astype(bool)
        auc_a, auc_b = roc_auc_score(y[a], p[a]), roc_auc_score(y[b], p[b])
        pv, lo, hi = boot_diff(y[a], p[a], y[b], p[b])
        rows.append(dict(dataset=name, comparison=label, n_a=int(a.sum()), n_b=int(b.sum()), auc_a=auc_a,
                         auc_b=auc_b, auc_diff=auc_a - auc_b, ci_lo=lo, ci_hi=hi, p_value=pv))

out = pd.DataFrame(rows)
out.to_csv(HERE / "subgroup_auc_tests.csv", index=False)
print(out.round(3).to_string(index=False))
