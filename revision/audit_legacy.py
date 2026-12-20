# Optional overlap audit with a local linkage file; not used in any analysis
import json
import pandas as pd
from cohort_common import DATA_DIR, RESULTS_DIR
from metrics import auc_ci

def main():
    p=pd.read_csv(DATA_DIR/"preds_landmark_external.csv")
    prior=pd.read_csv(DATA_DIR/"legacy_overlap.csv")
    d=p.merge(prior,on=["stay_id","hospitalid","y"],validate="1:1")
    assert len(d)==len(p)==len(prior)
    assert not (d.prior_dev_stay & ~d.prior_stay).any()
    assert not (d.prior_dev_site & ~d.prior_any_site).any()
    res={"overlap":{"patients":len(d),"hospitals":int(d.hospitalid.nunique()),
                    "dev_stays":int(d.prior_dev_stay.sum()),"original_stays":int(d.prior_stay.sum()),
                    "dev_hospitals":int(d[d.prior_dev_site].hospitalid.nunique())}}
    for name,col in [("outside_original_development_hospitals","prior_dev_site"),
                     ("outside_all_original_hospitals","prior_any_site"),
                     ("stays_absent_from_original_development","prior_dev_stay"),
                     ("stays_absent_from_original_cohort","prior_stay")]:
        g=d[~d[col]]
        events=int(g.y.sum())
        res[name]={"patients":len(g),"events":events,"hospitals":int(g.hospitalid.nunique()),
                   "mean_risk":float(g.p_cal.mean()),"auc_ci":list(auc_ci(g.y,g.p_raw)) if min(events,len(g)-events)>=5 else None}
    (RESULTS_DIR/"legacy_overlap_aggregate.json").write_text(json.dumps(res,indent=2),encoding="utf8")
    print(res)

if __name__=="__main__":
    main()
