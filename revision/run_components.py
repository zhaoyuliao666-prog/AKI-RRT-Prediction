# Exploratory component-removal refits; not used to choose the model
import os
for var, val in [('OPENBLAS_NUM_THREADS','1'),('MKL_NUM_THREADS','1'),('OMP_NUM_THREADS','4')]:
    os.environ[var]=val
import json
import numpy as np
import pandas as pd
import common, model, metrics
from cohort_common import DATA_DIR,RESULTS_DIR

def fit_variant(dev,ext,omit=None,derived=True):
    names=model.BASE_NAMES
    features=[f for f in common.FEATURES if derived or not (f.endswith("_change") or f=="bun_creat_ratio_k2")]
    # This single-process driver changes the learner list for this refit only.
    try:
        model.BASE_NAMES=[n for n in names if n!=omit]
        factory=lambda: model.RRTModel(features,model.PS_FEATURES['landmark'])
        y=dev.y.to_numpy()
        internal=model.oof_predict(factory,dev,y)
        external=factory().fit(dev,y).predict(ext)
        return [internal,external]
    finally:
        model.BASE_NAMES=names

def main():
    d=common.build_design(common.load_cohorts(),"landmark")
    cohorts=[d[d.source==s].reset_index(drop=True) for s in ["MIMIC-IV","eICU"]]
    ref=[pd.read_csv(DATA_DIR/f"preds_landmark_{k}.csv") for k in ['internal','external']]
    sec=[pd.read_csv(DATA_DIR/f"preds_secondary_{k}.csv") for k in ['internal','external']]
    for g,r,s in zip(cohorts,ref,sec):
        for t in [r,s]:
            assert np.array_equal(g.stay_id,t.stay_id) and np.array_equal(g.y,t.y)
        assert np.allclose(r.p_raw,s.p_stacking,atol=1e-10,rtol=0)
    scores={"full":[r.p_raw.to_numpy() for r in ref],
            "no_catboost":fit_variant(*cohorts,omit='catboost'),
            "no_extra_trees":fit_variant(*cohorts,omit='extra_trees'),
            "unweighted":[x.p_stacking_unweighted.to_numpy() for x in sec],
            "no_derived":fit_variant(*cohorts,derived=False),
            "lgb":[x.p_lgb.to_numpy() for x in sec]}
    out={}
    for name,values in scores.items():
        out[name]={}
        for i,key in enumerate(["internal_oof","external"]):
            y=cohorts[i].y.to_numpy()
            assert len(values[i])==len(y) and np.isfinite(values[i]).all()
            auc,lo,hi=metrics.auc_ci(y,values[i])
            diff=metrics.delong(y,values[i],scores["full"][i])
            out[name][key]={"auc":auc,"ci":[lo,hi],"difference":diff["diff"],
                            "difference_ci":[diff["lo"],diff["hi"]]}
        print(name,*(round(v['auc'],5) for v in out[name].values()),flush=True)
    (RESULTS_DIR/'components_landmark.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')

if __name__=="__main__":
    main()
