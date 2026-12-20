import numpy as np
import pandas as pd
import common
from test_common import make_rows
from cohort_common import urine_rates


def test_first_in_icu_event():
    d = common.build_design(make_rows(t_rrt=[np.nan, 49, 31, 43],
        t_icu_out=[35, 28, 31, 46], t_death=[40, 32, 31, 46]), "landmark")
    assert list(d.event_type) == ["discharge","discharge","rrt","rrt"]
    assert list(d.y) == [0,0,1,1]


def test_prior_dialysis_screen():
    df = make_rows(t_rrt_alt=[24,25,np.nan,60], t_pd=[np.nan,4,25,90])
    assert list(common.build_design(df,"landmark").stay_id) == [2,3]


def test_unavailable_weight_masks_derived_features():
    df = make_rows(weight_t=[1,25], uo_k1=[.4,.3],uo_k2=[.8,.4])
    assert common.build_design(df,"onset")[["weight","uo_k1"]].isna().all().all()
    d = common.build_design(df,"landmark")
    assert np.isclose(d.uo_change.iloc[0],.4)
    assert d.loc[1,["weight","uo_k1","uo_k2","uo_change"]].isna().all()


def test_urine_must_be_charted_in_time():
    uo=pd.DataFrame(dict(id=[1,1,1],t=[-2,5,15],recorded=[1,20,25],ml=[250,1200,2400]))
    c=pd.DataFrame(dict(t_icu_in=[-24],weight=[50]),index=[1])
    u=urine_rates(uo,c)
    assert pd.isna(u.uo_k1.iloc[0]) and u.uo_k2.iloc[0] == 1

