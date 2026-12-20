# Paired DeLong tests of the final stacking model against each comparator
import contextlib, io, json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
from scipy import stats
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

def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]: k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t; return out

def delong(y, p1, p2):
    # Fast DeLong (Sun & Xu 2014) for two correlated AUCs; returns auc1, auc2, z, two-sided p
    y = np.asarray(y).astype(int); pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum(); aucs, v10, v01 = [], [], []
    for p in (p1, p2):
        p = np.asarray(p, float); X, Y = p[pos], p[neg]
        tx, ty, tz = _midrank(X), _midrank(Y), _midrank(np.concatenate([X, Y]))
        aucs.append(tz[:m].sum() / m / n - (m + 1) / 2 / n)
        v10.append((tz[:m] - tx) / n); v01.append(1 - (tz[m:] - ty) / m)
    S = np.cov(np.vstack(v10)) / m + np.cov(np.vstack(v01)) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0], aucs[1], float(z), float(2 * stats.norm.sf(abs(z)))

with contextlib.redirect_stdout(io.StringIO()):
    m, e = o.load_and_prepare()
    tr, te, va, ex = o.fuse_and_split(m, e)
    feats_all = o.BASE_FEATURES + o.DERIVED_FEATURES + ["ps_k1", "ps_k2"]
    tr, te, va, ex, _ = o.leakage_safe_impute(tr, te, va, ex, feats_all)
    o.compute_propensity_scores(tr, te, va, ex)
ck = joblib.load(ROOT / "scripts" / "fusion_results" / "fusion_stacking.pkl")
def score(d):
    X = pd.DataFrame(ck["scaler"].transform(d[ck["features"]].fillna(0)), columns=ck["features"], index=d.index)
    return ck["model"].predict_proba(X)[:, 1]
stk = {"test": score(te), "ext": score(ex)}
y = {"test": te[o.TARGET].astype(int).values, "ext": ex[o.TARGET].astype(int).values}

B = np.load(HERE / "baseline_predictions_local_only.npz")
assert (B["y_test"] == y["test"]).all() and (B["y_ext"] == y["ext"]).all(), "baseline rows not aligned"
comp = {k: {"test": B[k + "_test"], "ext": B[k + "_ext"]} for k in ("LogisticRegression", "LightGBM", "RandomForest", "XGBoost")}
deep = json.load(open(ROOT / "scripts" / "fusion_results" / "deep_baselines.json", encoding="utf-8"))
for name in ("LSTM", "DuETT_style_transformer"):
    yt, ye = np.array(deep[name]["test"]["y_true"]), np.array(deep[name]["external"]["y_true"])
    aligned = (yt == y["test"]).all() and (ye == y["ext"]).all()
    comp[name] = {"test": np.array(deep[name]["test"]["y_prob"]), "ext": np.array(deep[name]["external"]["y_prob"]), "aligned_by_label": bool(aligned)}

res = {"stacking_auc": {k: roc_auc_score(y[k], stk[k]) for k in y}, "n": {k: int(len(y[k])) for k in y}, "comparisons": {}}
for name, c in comp.items():
    res["comparisons"][name] = {}
    if "aligned_by_label" in c: res["comparisons"][name]["aligned_by_label"] = c["aligned_by_label"]
    for k in ("test", "ext"):
        a1, a2, z, p = delong(y[k], stk[k], c[k])
        res["comparisons"][name][k] = {"auc_stacking": a1, "auc_comparator": a2, "z": z, "p": p}
json.dump(res, open(HERE / "delong_results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"stacking AUC test {res['stacking_auc']['test']:.4f}  ext {res['stacking_auc']['ext']:.4f}")
for name, r in res["comparisons"].items():
    print(f"{name:26s} aligned={r.get('aligned_by_label','-')}  test: {r['test']['auc_comparator']:.4f} p={r['test']['p']:.3g}   ext: {r['ext']['auc_comparator']:.4f} p={r['ext']['p']:.3g}")
