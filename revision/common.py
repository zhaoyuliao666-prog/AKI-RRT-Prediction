# Prediction designs (landmark, onset), pre-specified predictors and data splits
import numpy as np
import pandas as pd

from cohort_common import DATA_DIR, LABS, LANDMARK_H

HORIZON_H = 48.0
SEED = 2026
DESIGNS = {"landmark": LANDMARK_H, "onset": 0.0}

_DEMO = ["age", "male", "weight", "hours_icu_to_t0"]
_K1 = [f"{lab}_k1" for lab in LABS] + ["uo_k1"]
_K2 = [f"{lab}_k2" for lab in LABS] + ["uo_k2"]
_CHANGE = [f"{lab}_change" for lab in ["creat", "bun", "pot", "ph", "bicarb", "uo"]]

FEATURES = _DEMO + ["mv", "vaso"] + _K1 + _K2 + _CHANGE + ["bun_creat_ratio_k2"]
FEATURES_ONSET = _DEMO + ["mv", "vaso"] + _K1 + ["bun_creat_ratio_k1"]


def load_cohorts() -> pd.DataFrame:
    m = pd.read_csv(DATA_DIR / "mimic_cohort.csv")
    e = pd.read_csv(DATA_DIR / "eicu_cohort.csv")
    return pd.concat([m, e], ignore_index=True)


def assert_no_leakage(df: pd.DataFrame, design: str) -> None:
    # Every predictor must be measured at or before the prediction time
    p = DESIGNS[design]
    k2_times = df[[f"{lab}_k2_t" for lab in LABS]]
    if design == "landmark":
        assert not (k2_times > p).any().any(), "k2 value measured after the landmark"
    feats = FEATURES if design == "landmark" else FEATURES_ONSET
    if design == "onset":
        assert not any(("_k2" in f) or ("change" in f) for f in feats)


def prior_rrt(df, p):
    return df[["t_rrt","t_rrt_alt","t_pd"]].le(p).any(axis=1)


def build_design(df: pd.DataFrame, design: str) -> pd.DataFrame:
    # At-risk cohort at the prediction time, predictors, outcome and first event type
    p = DESIGNS[design]
    assert_no_leakage(df, design)
    organ = (df["t_mv"] <= p) | (df["t_vaso"] <= p)
    alive = (df["t_death"].isna() | (df["t_death"] > p)) & (df["t_icu_out"] > p)
    d = df[organ & alive & ~prior_rrt(df,p) & (df.t_icu_in <= p)].copy()
    late = ~(d["weight_t"] <= p)
    d.loc[late, ["weight", "uo_k1", "uo_k2"]] = np.nan
    assert (d.weight.isna() | (d.weight_t <= p)).all()
    assert not prior_rrt(d,p).any()

    d["mv"] = (d["t_mv"] <= p).astype(int)
    d["vaso"] = (d["t_vaso"] <= p).astype(int)
    d["hours_icu_to_t0"] = -d["t_icu_in"]
    for lab in ["creat", "bun", "pot", "ph", "bicarb", "uo"]:
        d[f"{lab}_change"] = d[f"{lab}_k2"] - d[f"{lab}_k1"]
    d["bun_creat_ratio_k1"] = d["bun_k1"] / d["creat_k1"]
    d["bun_creat_ratio_k2"] = d["bun_k2"] / d["creat_k2"]

    end = p + HORIZON_H
    # If tied, primary RRT takes priority over death, then discharge.
    first = d[["t_rrt","t_death","t_icu_out"]].min(axis=1)
    rrt = (first <= end) & d.t_rrt.eq(first)
    death = (first <= end) & d.t_death.eq(first) & ~rrt
    disch = (first <= end) & ~rrt & ~death
    d["y"] = rrt.astype(int)
    d["event_type"] = np.select([rrt, death, disch], ["rrt", "death", "discharge"], default="none")
    d["design"] = design
    return d.reset_index(drop=True)


def features_for(design: str) -> list:
    return FEATURES if design == "landmark" else FEATURES_ONSET


def hospital_split(df: pd.DataFrame, frac_holdout: float = 0.5, seed: int = SEED) -> pd.Series:
    # eICU hospitals randomly assigned to 'dev' or 'holdout'; MIMIC-IV rows are 'dev'
    hosp = np.sort(df.loc[df["source"] == "eICU", "hospitalid"].unique())
    rng = np.random.default_rng(seed)
    held = set(rng.choice(hosp, size=int(round(len(hosp) * frac_holdout)), replace=False))
    out = np.where((df["source"] == "eICU") & df["hospitalid"].isin(held), "holdout", "dev")
    return pd.Series(out, index=df.index)
