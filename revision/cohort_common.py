# Shared cohort helpers; times are hours from T0 and the landmark is L = T0 + 24 h
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

LANDMARK_H = 24.0          # prediction time after T0
K1_LOOKBACK_H = 48.0       # k1 = last value in [T0-48h, T0]
UO_MIN_HOURS = 6.0         # minimum observed hours for a urine-output rate

# Plausible ranges (identical units in both databases: mg/dL, mmol/L, pH units)
LAB_RANGES = {
    "creat": (0.1, 25.0),
    "bun": (1.0, 300.0),
    "pot": (1.5, 9.5),
    "ph": (6.5, 8.0),
    "bicarb": (3.0, 60.0),
    "lactate": (0.1, 30.0),
}
LABS = list(LAB_RANGES)

# Vasopressors only (inotropes dobutamine/milrinone excluded in both databases)
VASOPRESSORS = ["norepinephrine", "epinephrine", "dopamine", "phenylephrine", "vasopressin"]


def kdigo_creat_stage(creat: pd.Series, low_48h: pd.Series, low_7d: pd.Series) -> pd.Series:
    # KDIGO serum-creatinine stage, same rule as mimic-code kdigo_stages
    stage = np.select(
        [
            creat >= 3.0 * low_7d,
            (creat >= 4.0) & ((low_48h <= 3.7) | (creat >= 1.5 * low_7d)),
            creat >= 2.0 * low_7d,
            creat >= low_48h + 0.3,
            creat >= 1.5 * low_7d,
        ],
        [3, 3, 2, 1, 1],
        default=0,
    )
    return pd.Series(stage, index=creat.index)


def rolling_lows(df: pd.DataFrame, id_col: str, t_col_h: str, val_col: str) -> pd.DataFrame:
    # Add creat_low_48h and creat_low_7d (inclusive look-back minima) per id
    d = df.sort_values([id_col, t_col_h]).copy()
    d["_dt"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(d[t_col_h], unit="h")
    g = d.groupby(id_col, sort=False)
    d["low_48h"] = g.rolling("48h", on="_dt", closed="both")[val_col].min().to_numpy()
    d["low_7d"] = g.rolling("7D", on="_dt", closed="both")[val_col].min().to_numpy()
    return d.drop(columns="_dt")


def window_last(events: pd.DataFrame, name: str) -> pd.DataFrame:
    # Last value in [-48, 0] h (k1) and in (0, 24] h (k2), with the time of k2
    lo, hi = LAB_RANGES[name]
    ev = events[(events["value"] >= lo) & (events["value"] <= hi)].sort_values(["id", "t", "value"])
    k1 = ev[(ev["t"] >= -K1_LOOKBACK_H) & (ev["t"] <= 0)].groupby("id").last()
    k2 = ev[(ev["t"] > 0) & (ev["t"] <= LANDMARK_H)].groupby("id").last()
    out = pd.DataFrame(index=pd.Index(ev["id"].unique(), name="id"))
    out[f"{name}_k1"] = k1["value"]
    out[f"{name}_k2"] = k2["value"]
    out[f"{name}_k2_t"] = k2["t"]
    return out


def urine_rates(uo: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    # Urine output in mL/kg/h before and after T0 (needs >= 6 h, a charted volume and a weight)
    res = pd.DataFrame(index=cohort.index)
    uo = uo[(uo["ml"] >= -5000) & (uo["ml"] <= 5000)].merge(
        cohort[["t_icu_in"]], left_on="id", right_index=True)
    for col, (a, b) in {"uo_k1": (-24.0, 0.0), "uo_k2": (0.0, LANDMARK_H)}.items():
        start = np.maximum(a, cohort["t_icu_in"])
        hours = b - start
        w = uo[(uo["t"] > np.maximum(a, uo["t_icu_in"])) & (uo["t"] <= b)]
        if "recorded" in w:
            w = w[w["recorded"] <= b]
        total = w.groupby("id")["ml"].sum().clip(lower=0).reindex(cohort.index)
        rate = total / cohort["weight"] / hours
        ok = (hours >= UO_MIN_HOURS) & total.notna() & cohort["weight"].notna()
        res[col] = rate.where(ok)
    return res


def harmonize_race(s: pd.Series) -> pd.Series:
    s = s.fillna("").str.upper()
    out = np.select(
        [s.str.contains("WHITE|CAUCASIAN"), s.str.contains("BLACK|AFRICAN"),
         s.str.contains("HISPANIC|LATINO"), s.str.contains("ASIAN")],
        ["White", "Black", "Hispanic", "Asian"], default="Other/Unknown")
    return pd.Series(out, index=s.index)


class Flow:
    # Records cohort-construction counts for the flow diagram

    def __init__(self, source: str):
        self.source = source
        self.steps = []

    def add(self, step: str, n: int, note: str = ""):
        self.steps.append({"step": step, "n": int(n), "note": note})
        print(f"[{self.source}] {step}: {n}" + (f"  ({note})" if note else ""), flush=True)

    def save(self):
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / "flow_counts.json"
        allc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        allc[self.source] = self.steps
        path.write_text(json.dumps(allc, indent=2, ensure_ascii=False), encoding="utf-8")


COHORT_COLUMNS = (
    ["pid", "stay_id", "source", "hospitalid", "region", "age", "male", "race", "weight",
     "weight_t", "t_icu_in", "t_icu_out", "t_death", "t_rrt", "t_rrt_alt", "t_pd", "t_mv", "t_vaso"]
    + [f"{lab}_{k}" for lab in LABS for k in ("k1", "k2", "k2_t")]
    + ["uo_k1", "uo_k2"]
)


def finalize(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.copy()
    df["source"] = source
    missing = [c for c in COHORT_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"cohort is missing columns: {missing}")
    k2t = df[[f"{lab}_k2_t" for lab in LABS]]
    if (k2t > LANDMARK_H).any().any() or (k2t <= 0).any().any():
        raise AssertionError("k2 measurement outside (T0, T0+24h]")
    DATA_DIR.mkdir(exist_ok=True)
    out = df[COHORT_COLUMNS].sort_values("stay_id").reset_index(drop=True)
    assert (out.weight.isna() | (out.weight_t <= LANDMARK_H)).all()
    out.to_csv(DATA_DIR / f"{source.split('-')[0].lower()}_cohort.csv", index=False)
    return out
