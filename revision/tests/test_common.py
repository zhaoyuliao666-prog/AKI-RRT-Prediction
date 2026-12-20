import numpy as np
import pandas as pd
import pytest

import common
from cohort_common import COHORT_COLUMNS


def make_rows(**overrides):
    # One synthetic cohort row per entry; columns default to a valid at-risk patient
    n = max(len(v) for v in overrides.values())
    base = {c: [np.nan] * n for c in COHORT_COLUMNS}
    base.update(pid=list(range(n)), stay_id=list(range(n)), source=["MIMIC-IV"] * n,
                hospitalid=[0] * n, region=["Northeast"] * n, age=[60] * n, male=[1] * n,
                race=["White"] * n, weight=[80] * n, t_icu_in=[-10] * n, t_icu_out=[200] * n,
                t_mv=[-5] * n, t_vaso=[np.nan] * n, creat_k1=[4.0] * n, creat_k2=[4.5] * n,
                creat_k2_t=[20] * n)
    base.update(overrides)
    return pd.DataFrame(base)


def test_landmark_at_risk_and_outcome_window():
    df = make_rows(t_rrt=[10, 24, 30, 72, 80, np.nan])
    d = common.build_design(df, "landmark")
    assert list(d["t_rrt"].fillna(-1)) == [30, 72, 80, -1]      # RRT <= 24 h excluded
    assert list(d["y"]) == [1, 1, 0, 0]                          # event iff 24 < t_rrt <= 72


def test_landmark_requires_alive_in_icu_and_organ_support():
    df = make_rows(t_death=[20, 30, np.nan, np.nan], t_icu_out=[200, 200, 23, 200],
                   t_mv=[-5, -5, -5, 25], t_rrt=[np.nan] * 4)
    d = common.build_design(df, "landmark")
    assert list(d["t_death"]) == [30]                            # died <=24 h, left ICU, no support excluded
    assert d["event_type"].iloc[0] == "death" and d["y"].iloc[0] == 0


def test_onset_design_uses_k1_only():
    assert not [f for f in common.FEATURES_ONSET if "k2" in f or "change" in f]
    df = make_rows(t_rrt=[0, 0.5, 48, 49])
    d = common.build_design(df, "onset")
    assert list(d["y"]) == [1, 1, 0]                             # RRT at T0 excluded; (0, 48] is an event


def test_no_leakage_guard_raises():
    df = make_rows(t_rrt=[np.nan], creat_k2_t=[30])
    with pytest.raises(AssertionError):
        common.build_design(df, "landmark")


def test_hospital_split_disjoint():
    df = make_rows(t_rrt=[np.nan] * 40, hospitalid=[i % 10 + 1 for i in range(40)],
                   source=["eICU"] * 40)
    s = common.hospital_split(df, frac_holdout=0.5, seed=2026)
    hold = set(df.loc[s == "holdout", "hospitalid"])
    dev = set(df.loc[s == "dev", "hospitalid"])
    assert hold and dev and not (hold & dev)
