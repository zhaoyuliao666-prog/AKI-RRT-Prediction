# Check data boundaries, labels and cross-file predictions without releasing records
import json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base))
import common
def read(n):return json.loads((base/'results'/n).read_text(encoding='utf8'))
coh=common.load_cohorts()
for design,origin in common.DESIGNS.items():
    d=common.build_design(coh,design)
    assert not d.duplicated(['source','pid']).any()
    assert d.t_icu_in.le(origin).all()
    assert d.t_icu_out.gt(origin).all()
    assert (d.weight.isna()|(d.weight_t<=origin)).all()
    assert not (d[['t_rrt','t_rrt_alt','t_pd']]<=origin).any().any()
    early=d[['t_rrt','t_death','t_icu_out']].fillna(np.inf).to_numpy().argmin(axis=1)
    cats=np.array(['rrt','death','discharge'])[early]
    cats[d[['t_rrt','t_death','t_icu_out']].min(axis=1)>origin+48]='none'
    assert (d.event_type==cats).all()
    print(design, d.groupby('source').agg(n=('y','size'),events=('y','sum'),creat=('creat_k1','count'),weight=('weight','count')).to_dict())
    frozen=base/"results"/"frozen"/design
    meta=read(f"frozen/{design}/manifest.json")
    for name,digest in meta["sha256"].items():
        assert hashlib.sha256((base/name).read_bytes()).hexdigest()==digest,name
    assert hashlib.sha256((base/"data"/f"preds_{design}_internal.csv").read_bytes()).hexdigest()==meta["internal_sha256"]
    assert hashlib.sha256((frozen/"model.pkl").read_bytes()).hexdigest()==meta["model_sha256"]
    main=read(f'main_{design}.json')
    for src,part,key in [('MIMIC-IV','internal','internal_oof'),('eICU','external','external')]:
        q=d[d.source==src]
        x=pd.read_csv(base/'data'/f'preds_{design}_{part}.csv')
        assert np.array_equal(q.stay_id,x.stay_id)
        assert np.array_equal(q.y,x.y)
        assert abs(roc_auc_score(x.y,x.p_raw)-main[key]['raw']['auc'])<1e-10
        assert np.isclose(((x.p_cal-x.y)**2).mean(),main[key]['calibrated']['brier'])
        cut=x.fold_threshold if part=='internal' else main['manifest']['threshold_raw_scale']
        pred=x.p_raw>=cut
        assert (pred & x.y.eq(1)).sum()==main[key]['raw']['tp']
        if part=='external':
            assert np.array_equal(pred,x.p_cal>=main[key]['calibrated']['threshold'])
        if design=='landmark':
            z=pd.read_csv(base/'data'/f'preds_secondary_{part}.csv')
            assert np.array_equal(z.stay_id,x.stay_id)
            assert np.allclose(z.p_stacking,x.p_raw,atol=1e-6)
            check=read('secondary_landmark.json')
            assert check['hospital_split']['overlap_hospitals']==0
            for name,res in check['models'].items():
                assert abs(roc_auc_score(x.y,z['p_'+name])-res[key]['auc'])<1e-10
            comp=read('competing_landmark.json')[key]
            assert comp['event_counts']==q.event_type.value_counts().to_dict()
    print('verified',design)



