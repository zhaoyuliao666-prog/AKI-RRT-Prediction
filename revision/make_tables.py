# Write the LaTeX tables and number macros from revision/results/*.json
import json
import os
from pathlib import Path

import numpy as np

import common
from cohort_common import RESULTS_DIR

OUT = Path(os.environ.get("MANUSCRIPT_DIR", Path(__file__).resolve().parents[1] / "manuscript")) / "tables"
R = lambda n: json.loads((RESULTS_DIR / n).read_text(encoding="utf-8"))
f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"
pct = lambda x: f"{100 * x:.1f}"
pv = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"


def ci(v, lo, hi, f=f3):
    return f"{f(v)} ({f(lo)}--{f(hi)})"


NAMES = {"stacking": "Ensemble, weighted (primary)", "stacking_unweighted": "Ensemble, unweighted",
         "lr": "Logistic regression", "lgb": "LightGBM", "xgb": "XGBoost", "rf": "Random forest",
         "catboost": "CatBoost", "extra_trees": "Extra trees", "mlp": "Multilayer perceptron"}
FEAT_ROWS = [("age", "Age, years"), ("weight", "Weight, kg"), ("hours_icu_to_t0", "ICU admission to T0, h"),
             ("creat_k1", "Creatinine at T0, mg/dL"), ("creat_k2", "Creatinine, 0--24 h, mg/dL"),
             ("bun_k2", "BUN, 0--24 h, mg/dL"), ("pot_k2", "Potassium, 0--24 h, mmol/L"),
             ("ph_k2", "pH, 0--24 h"), ("bicarb_k2", "Bicarbonate, 0--24 h, mmol/L"),
             ("lactate_k2", "Lactate, 0--24 h, mmol/L"), ("uo_k1", "Urine output before T0, mL/kg/h"),
             ("uo_k2", "Urine output, 0--24 h, mL/kg/h")]


def table1(main):
    dev, ext = main["cohort"]["development"], main["cohort"]["external"]
    rows = [r"\begin{tabular}{@{}lll@{}}", r"\toprule",
            r"Characteristic & MIMIC-IV (development) & eICU-CRD (external) \\", r"\midrule",
            f"Patients, n & {dev['n']:,} & {ext['n']:,} \\\\",
            f"Hospitals, n & 1 & {ext['hospitals']} \\\\",
            f"Male sex, n (\\%) & {dev['male']:,} ({pct(dev['male'] / dev['n'])}) & {ext['male']:,} ({pct(ext['male'] / ext['n'])}) \\\\",
            f"Invasive ventilation by landmark, n (\\%) & {dev['mv_n']:,} ({pct(dev['mv_n'] / dev['n'])}) & {ext['mv_n']:,} ({pct(ext['mv_n'] / ext['n'])}) \\\\",
            f"Vasopressor by landmark, n (\\%) & {dev['vaso_n']:,} ({pct(dev['vaso_n'] / dev['n'])}) & {ext['vaso_n']:,} ({pct(ext['vaso_n'] / ext['n'])}) \\\\",
            r"Race/ethnicity \\"]
    for race in ["White", "Black", "Hispanic", "Asian", "Other/Unknown"]:
        a, b = dev["race"].get(race, 0), ext["race"].get(race, 0)
        rows.append(f"\\quad {race}, n (\\%) & {a:,} ({pct(a / dev['n'])}) & {b:,} ({pct(b / ext['n'])}) \\\\")
    for key, lab in FEAT_ROWS:
        a, b = dev[key], ext[key]
        cell = lambda s: f"{s['median']:.2f} ({s['q1']:.2f}--{s['q3']:.2f})" if abs(s["median"]) < 10 else \
            f"{s['median']:.0f} ({s['q1']:.0f}--{s['q3']:.0f})"
        miss = lambda s: f" [{100 * s['missing']:.0f}\\%]" if s["missing"] >= 0.005 else ""
        rows.append(f"{lab} & {cell(a)}{miss(a)} & {cell(b)}{miss(b)} \\\\")
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{3}{@{}l}{First event within 48 h of the landmark, n (\%)} \\")
    for ev, lab in [("rrt", "RRT initiated (outcome)"), ("death", "Death without RRT"),
                    ("discharge", "ICU discharge without RRT"), ("none", "None (in ICU, alive, no RRT)")]:
        a, b = dev["event_type"].get(ev, 0), ext["event_type"].get(ev, 0)
        rows.append(f"\\quad {lab} & {a:,} ({pct(a / dev['n'])}) & {b:,} ({pct(b / ext['n'])}) \\\\")
    a, b = dev["t_rrt"], ext["t_rrt"]
    rows.append(f"Time from T0 to RRT among events, h & {a['median']:.1f} ({a['q1']:.1f}--{a['q3']:.1f}) & "
                f"{b['median']:.1f} ({b['q1']:.1f}--{b['q3']:.1f}) \\\\")
    rows += [r"\botrule", r"\end{tabular}"]
    return "\n".join(rows)


def table_perf(main):
    rows = [r"\begin{tabular}{@{}p{4.4cm}ll@{}}", r"\toprule",
            r"Metric & Internal (MIMIC-IV) & External (eICU-CRD) \\", r"\midrule"]
    I, E = main["internal_oof"], main["external"]
    rows.append(f"Patients / events & {I['raw']['n']:,} / {I['raw']['events']} & {E['raw']['n']:,} / {E['raw']['events']} \\\\")
    rows.append(f"AUC, raw (DeLong 95\\% CI) & {ci(I['raw']['auc'], *I['auc_delong_ci'])} & {ci(E['raw']['auc'], *E['auc_delong_ci'])} \\\\")
    for k, lab in [("auprc", "AUPRC"), ("brier", "Brier score, raw")]:
        rows.append(f"{lab} & {ci(I['raw'][k], *I['bca_ci'][k])} & {ci(E['raw'][k], *E['bca_ci'][k])} \\\\")
    rows.append(f"Brier score, recalibrated & {ci(I['calibrated']['brier'], *I['bca_ci']['brier_calibrated'])} & "
                f"{ci(E['calibrated']['brier'], *E['bca_ci']['brier_calibrated'])} \\\\")
    for scale, lab in [("raw", "raw"), ("calibrated", "recalibrated")]:
        rows.append(f"Calibration slope / intercept, {lab} & {f2(I[scale]['cal_slope'])} / {f2(I[scale]['cal_intercept'])} & "
                    f"{f2(E[scale]['cal_slope'])} / {f2(E[scale]['cal_intercept'])} \\\\")
        rows.append(f"Mean predicted risk, {lab} (observed) & {f3(I[scale]['mean_pred'])} ({f3(I[scale]['prevalence'])}) & "
                    f"{f3(E[scale]['mean_pred'])} ({f3(E[scale]['prevalence'])}) \\\\")
    rows.append(r"\midrule")
    thr = main["manifest"]["threshold_raw_scale"]
    rows.append(f"\\multicolumn{{3}}{{@{{}}l}}{{Raw cut-off: fold-specific internally, $\\tau={thr:.3f}$ externally}} \\\\")
    for k, lab in [("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("ppv", "PPV"), ("npv", "NPV")]:
        rows.append(f"\\quad {lab} & {ci(I['raw'][k], *I['bca_ci'][k])} & {ci(E['raw'][k], *E['bca_ci'][k])} \\\\")
    rows += [r"\botrule", r"\end{tabular}"]
    return "\n".join(rows)


def table_models(sec):
    rows = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
            r"Model & Internal AUC & $p$ vs primary & External AUC & $p$ vs primary \\", r"\midrule"]
    for k, v in sec["models"].items():
        i, e = v["internal_oof"], v["external"]
        if k == "stacking":
            pi = pe = "--"
        else:
            d = sec["delong_vs_stacking"][k]
            pi, pe = pv(d["internal_oof"]["p"]), pv(d["external"]["p"])
        rows.append(f"{NAMES[k]} & {ci(i['auc'], *i['auc_ci'])} & {pi} & {ci(e['auc'], *e['auc_ci'])} & {pe} \\\\")
    rows += [r"\botrule", r"\end{tabular}"]
    return "\n".join(rows)


def table_validation(sec, rec, onset):
    hs = sec["hospital_split"]
    rows = [r"\begin{tabular}{@{}p{4.4cm}lll@{}}", r"\toprule",
            r"Analysis (development $\rightarrow$ validation) & Validation n / events & AUC (95\% CI) & Cal. slope / intercept\textsuperscript{a} \\",
            r"\midrule"]
    add = lambda lab, m: rows.append(f"{lab} & {m['n']:,} / {m['events']} & {ci(m['auc'], *m['auc_ci'])} & "
                                     f"{f2(m['slope_cal'])} / {f2(m['intercept_cal'])} \\\\")
    rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{Hospital-level split of eICU ({hs['holdout_hospitals']} held-out hospitals, "
                f"{hs['overlap_hospitals']} shared with development)}}}} \\\\")
    add("\\quad MIMIC-IV $\\rightarrow$ held-out hospitals", hs["mimic_only"]["holdout"])
    add(f"\\quad MIMIC-IV + {hs['dev_eicu_hospitals']} eICU hospitals $\\rightarrow$ held-out", hs["pooled_mimic_plus_eicu_dev"]["holdout"])
    add(f"\\quad {hs['dev_eicu_hospitals']} eICU hospitals only $\\rightarrow$ held-out", hs["eicu_dev_only"]["holdout"])
    rows.append(r"\multicolumn{4}{@{}l}{\textit{Reverse direction}} \\")
    add("\\quad eICU-CRD $\\rightarrow$ MIMIC-IV", sec["eicu_to_mimic"]["mimic"])
    rows.append(r"\multicolumn{4}{@{}l}{\textit{Alternative designs and outcome definitions (MIMIC-IV $\rightarrow$ eICU-CRD)}} \\")
    tk = sec["top_k"]
    add(f"\\quad Ten most frequently recorded predictors", tk["external"])
    add("\\quad Excluding competing events", sec["complete_followup"]["external"])
    u = rec["union_outcome"]
    rows.append(f"\\quad RRT recorded in either eICU source & {u['n']:,} / {u['events']} & {ci(u['auc'], *u['auc_ci'])} & -- \\\\")
    oe = onset["external"]
    rows.append(f"\\quad Onset design (prediction at T0, k1 only) & {oe['raw']['n']:,} / {oe['raw']['events']} & "
                f"{ci(oe['raw']['auc'], *oe['auc_delong_ci'])} & {f2(oe['calibrated']['cal_slope'])} / {f2(oe['calibrated']['cal_intercept'])} \\\\")
    rows += [r"\botrule", r"\end{tabular}"]
    return "\n".join(rows)


def table_subgroups(sec):
    rows = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
            r"Subgroup & \multicolumn{2}{l}{Internal (MIMIC-IV OOF)} & \multicolumn{2}{l}{External (eICU-CRD)} & \\",
            r" & n / events & AUC (95\% CI) & n / events & AUC (95\% CI) & $p$\textsuperscript{a} \\", r"\midrule"]
    I, E = sec["subgroups"]["internal_oof"], sec["subgroups"]["external"]
    for col in I:
        for g in [k for k in I[col] if k != "auc_difference_p"]:
            cell = lambda v: (f"{v['n']:,} / {v['events']}", ci(v["auc"], *v["auc_ci"])) if "auc" in v else \
                (f"{v['n']:,} / {v['events']}", "too few events")
            a, b = cell(I[col][g]), cell(E[col][g])
            p = pv(E[col]["auc_difference_p"]) if "auc_difference_p" in E[col] else "--"
            rows.append(f"{col.capitalize()}: {g.replace('>=', '$\\geq$').replace('<', '$<$').replace('Other/Unknown', 'other or unknown')} & {a[0]} & {a[1]} & {b[0]} & {b[1]} & {p} \\\\")
    reg = sec["external_by_region"]["region"]
    for g, v in reg.items():
        if isinstance(v, dict) and "auc" in v:
            rows.append(f"Region: {g} & -- & -- & {v['n']:,} / {v['events']} & {ci(v['auc'], *v['auc_ci'])} & -- \\\\")
    rows += [r"\botrule", r"\end{tabular}"]
    return "\n".join(rows)


def table_concordance(sec):
    c = sec["outcome_concordance"]
    rows = [r"\begin{tabular}{@{}lll@{}}", r"\toprule",
            r" & MIMIC-IV & eICU-CRD \\", r"\midrule",
            r"Primary RRT source & charted dialysis (\texttt{rrt}) & treatment table \\",
            r"Alternative RRT source & dialysis procedure events & intake/output dialysis records \\"]
    m, e = c["MIMIC-IV"], c["eICU"]
    rows += [f"Eligible patients & {m['n']:,} & {e['n']:,} \\\\",
             f"Any RRT, primary / alternative / both & {m['primary_any']} / {m['alternative_any']} / {m['both']} & "
             f"{e['primary_any']} / {e['alternative_any']} / {e['both']} \\\\",
             f"Agreement on any RRT, Cohen's $\\kappa$ & {f2(m['kappa_any_rrt'])} & {f2(e['kappa_any_rrt'])} \\\\",
             f"Start times within 6 h when both record RRT & {pct(m['start_within_6h'])}\\% & {pct(e['start_within_6h'])}\\% \\\\",
             f"Agreement on the landmark outcome, $\\kappa$ (\\%) & {f2(m['landmark_outcome_kappa'])} ({pct(m['landmark_outcome_agreement'])}) & "
             f"{f2(e['landmark_outcome_kappa'])} ({pct(e['landmark_outcome_agreement'])}) \\\\",
             r"\botrule", r"\end{tabular}"]
    return "\n".join(rows)


def macros(main, sec, rec, shap, comp, onset, flow, shift):
    I, E = main["internal_oof"], main["external"]
    dv = sec["delong_vs_stacking"]
    hs = sec["hospital_split"]
    nb = {k: {r["threshold"]: r for r in sec["dca"][k]} for k in sec["dca"]}
    m = {
        "NDev": f"{I['raw']['n']:,}", "EvDev": I["raw"]["events"], "NExt": f"{E['raw']['n']:,}", "EvExt": E["raw"]["events"],
        "PrevDev": pct(I["raw"]["prevalence"]), "PrevExt": pct(E["raw"]["prevalence"]),
        "HospExt": main["cohort"]["external"]["hospitals"], "HospEligible": flow["eICU"][4]["note"].split()[0],
        "AUCint": f3(I["raw"]["auc"]), "AUCintCI": f"{f3(I['auc_delong_ci'][0])}--{f3(I['auc_delong_ci'][1])}",
        "AUCext": f3(E["raw"]["auc"]), "AUCextCI": f"{f3(E['auc_delong_ci'][0])}--{f3(E['auc_delong_ci'][1])}",
        "BrierIntCal": f3(I["calibrated"]["brier"]), "BrierExtCal": f3(E["calibrated"]["brier"]),
        "SlopeExtCal": f2(E["calibrated"]["cal_slope"]), "InterceptExtCal": f2(E["calibrated"]["cal_intercept"]),
        "SlopeIntRaw": f2(I["raw"]["cal_slope"]), "InterceptIntRaw": f2(I["raw"]["cal_intercept"]),
        "SlopeExtRaw": f2(E["raw"]["cal_slope"]), "InterceptExtRaw": f2(E["raw"]["cal_intercept"]),
        "Thr": f3(main["manifest"]["threshold_raw_scale"]),
        "SensExt": pct(E["raw"]["sensitivity"]), "SpecExt": pct(E["raw"]["specificity"]),
        "PPVExt": pct(E["raw"]["ppv"]), "NPVExt": pct(E["raw"]["npv"]),
        "SensInt": pct(I["raw"]["sensitivity"]), "SpecInt": pct(I["raw"]["specificity"]),
        "LGBint": f3(sec["models"]["lgb"]["internal_oof"]["auc"]), "LGBext": f3(sec["models"]["lgb"]["external"]["auc"]),
        "LGBdiffInt": f3(dv["lgb"]["internal_oof"]["diff"]), "LGBpInt": pv(dv["lgb"]["internal_oof"]["p"]),
        "LGBdiffExt": f3(dv["lgb"]["external"]["diff"]), "LGBpExt": pv(dv["lgb"]["external"]["p"]),
        "RFpExt": pv(dv["rf"]["external"]["p"]), "RFext": f3(sec["models"]["rf"]["external"]["auc"]),
        "UnwInt": f3(sec["models"]["stacking_unweighted"]["internal_oof"]["auc"]),
        "UnwExt": f3(sec["models"]["stacking_unweighted"]["external"]["auc"]),
        "UnwpInt": pv(dv["stacking_unweighted"]["internal_oof"]["p"]), "UnwpExt": pv(dv["stacking_unweighted"]["external"]["p"]),
        "HospCalW": f2(sec["hospital_calibration"]["stacking"]["sd_log_oe"]),
        "HospCalU": f2(sec["hospital_calibration"]["stacking_unweighted"]["sd_log_oe"]),
        "HospCalN": sec["hospital_calibration"]["stacking"]["hospitals"],
        "HoldHosp": hs["holdout_hospitals"], "HoldAUCmimic": f3(hs["mimic_only"]["holdout"]["auc"]),
        "HoldAUCpooled": f3(hs["pooled_mimic_plus_eicu_dev"]["holdout"]["auc"]),
        "HoldAUCeicu": f3(hs["eicu_dev_only"]["holdout"]["auc"]),
        "ReverseAUC": f3(sec["eicu_to_mimic"]["mimic"]["auc"]),
        "TopKext": f3(sec["top_k"]["external"]["auc"]),
        "OnsetInt": f3(onset["internal_oof"]["raw"]["auc"]), "OnsetExt": f3(onset["external"]["raw"]["auc"]),
        "KappaMimic": f2(sec["outcome_concordance"]["MIMIC-IV"]["kappa_any_rrt"]),
        "KappaEicu": f2(sec["outcome_concordance"]["eICU"]["kappa_any_rrt"]),
        "UnionAUC": f3(rec["union_outcome"]["auc"]),
        "LocalSlope": f2(rec["local_recalibration"]["local_platt"]["cal_slope"]),
        "LocalIntercept": f2(rec["local_recalibration"]["local_platt"]["cal_intercept"]),
        "DevPlattSlopeHold": f2(rec["local_recalibration"]["development_platt"]["cal_slope"]),
        "DevPlattInterceptHold": f2(rec["local_recalibration"]["development_platt"]["cal_intercept"]),
        "ShapRho": f2(shap["lightgbm_exact_treeshap"]["spearman_with_ensemble"]),
        "ShapRecon": f"{shap['development']['max_reconstruction_error']:.1e}",
        "FGint": f2(comp["internal_oof"]["fine_gray_shr_per_sd_logit"][0]),
        "FGext": f2(comp["external"]["fine_gray_shr_per_sd_logit"][0]),
        "FGextCI": f"{f2(comp['external']['fine_gray_shr_per_sd_logit'][1])}--{f2(comp['external']['fine_gray_shr_per_sd_logit'][2])}",
        "NBextModel": f3(nb["external"][0.1]["model"]), "NBextAll": f3(nb["external"][0.1]["treat_all"]),
        "NBintModel": f3(nb["internal_oof"][0.15]["model"]), "NBintAll": f3(nb["internal_oof"][0.15]["treat_all"]),
    }
    for key, split in [("Int","internal_oof"),("Ext","external")]:
        diff = dv["lgb"][split]
        m["LGBci"+key] = f"${diff['lo']:.3f}$ to ${diff['hi']:.3f}$"
    pl = main["manifest"]["platt"]
    lt = np.log(main["manifest"]["threshold_raw_scale"] / (1 - main["manifest"]["threshold_raw_scale"]))
    m["PredExt"] = pct(E["calibrated"]["mean_pred"])
    rate = E["raw"]["prevalence"]
    m["ConstantBrierExt"] = f3(rate * (1 - rate))
    m["SlopeIntCal"] = f2(I["calibrated"]["cal_slope"])
    m["InterceptIntCal"] = f2(I["calibrated"]["cal_intercept"])
    m["DevHospN"] = f"{hs['eicu_dev_only']['development']['n']:,}"
    m["DevHospEv"] = hs['eicu_dev_only']['development']['events']
    m["HoldN"] = f"{hs['mimic_only']['holdout']['n']:,}"
    m["ThrCal"] = pct(1 / (1 + np.exp(-(pl["intercept"] + pl["slope"] * lt))))
    m["PlattA"], m["PlattB"] = f2(pl["intercept"]), f2(pl["slope"])
    sh = shift["summary"]
    m["ShiftWeaker"], m["ShiftN"] = sh["weaker_in_eicu"], sh["features_compared"]
    for f, key in [("creat_change", "CreatChg"), ("uo_k2", "UOk"), ("creat_k2", "CreatK")]:
        m[f"Uni{key}Mimic"], m[f"Uni{key}Eicu"] = f3(shift["MIMIC-IV"][f]["auc"]), f3(shift["eICU"][f]["auc"])
        m[f"Miss{key}Mimic"], m[f"Miss{key}Eicu"] = f"{100 * shift['MIMIC-IV'][f]['missing']:.0f}", f"{100 * shift['eICU'][f]['missing']:.0f}"
    for coh, key in [("internal_oof", "Int"), ("external", "Ext")]:
        good = [r["threshold"] for r in sec["dca"][coh] if r["model"] > max(r["treat_all"], 0) + 1e-9]
        m[f"DCA{key}Lo"], m[f"DCA{key}Hi"] = f"{100 * min(good):.0f}", f"{100 * max(good):.0f}"
        for t in ("1", "2", "3"):
            c = comp[coh]["cif_by_tertile"][t]
            m[f"CIF{key}T{'ABC'[int(t) - 1]}"] = pct(c["rrt"][-1])
            m[f"MeanPred{key}T{'ABC'[int(t) - 1]}"] = pct(c["mean_predicted"])
    m["UnionN"], m["UnionEv"] = f"{rec['union_outcome']['n']:,}", rec["union_outcome"]["events"]
    m["AltOutcomeAUC"] = f3(sec["external_alt_outcome_auc"])
    m["ExampleRaw"], m["ExampleCal"] = pct(shap["example_patient"]["predicted_raw"]), pct(shap["example_patient"]["predicted_recalibrated"])
    m["TopKdeltaP"] = pv(sec["top_k"]["delong_external_vs_full"]["p"])
    m["DevHosp"], m["HoldEv"] = hs["dev_eicu_hospitals"], hs["mimic_only"]["holdout"]["events"]
    m["ReverseIntAUC"] = f3(sec["eicu_to_mimic"]["internal_oof"]["auc"])
    vs = sec["subgroups"]["external"]["vasopressor"]
    m["VasoAUC"], m["NoVasoAUC"], m["VasoP"] = f3(vs["vasopressor"]["auc"]), f3(vs["no vasopressor"]["auc"]), pv(vs["auc_difference_p"])
    mvi = sec["subgroups"]["internal_oof"]["ventilation"]["no invasive ventilation"]
    m["NoMVIntAUC"], m["NoMVIntEv"] = f3(mvi["auc"]), mvi["events"]
    reg = [v["auc"] for v in sec["external_by_region"]["region"].values() if isinstance(v, dict) and "auc" in v]
    m["RegionLo"], m["RegionHi"] = f2(min(reg)), f2(max(reg))
    m["ExampleRawDec"] = f2(shap["example_patient"]["predicted_raw"])
    coh_all = common.load_cohorts()
    for src, key in [("MIMIC-IV", "Mimic"), ("eICU", "Eicu")]:
        g = coh_all[coh_all["source"] == src]
        organ = (g["t_mv"] <= 24.0) | (g["t_vaso"] <= 24.0)
        dead = organ & (g["t_death"] <= 24.0)
        out = organ & ~dead & (g["t_icu_out"] <= 24.0)
        rrt = organ & ~dead & ~out & common.prior_rrt(g,24.)
        m[f"AnyEarly{key}"] = int((organ & common.prior_rrt(g,24.)).sum())
        m[f"AltEarly{key}"] = int((rrt & ~(g.t_rrt <= 24) & ~(g.t_pd <= 24)).sum())
        m[f"Organ{key}"], m[f"DiedL{key}"] = f"{int(organ.sum()):,}", int(dead.sum())
        m[f"OutL{key}"], m[f"RRTL{key}"] = int(out.sum()), int(rrt.sum())
    for coh, key in [("internal_oof", "Int"), ("external", "Ext")]:
        m[f"CIFDeath{key}TC"] = pct(comp[coh]["cif_by_tertile"]["3"]["death"][-1])
    for k in ["LGBpInt","LGBpExt","UnwpInt","UnwpExt","VasoP","TopKdeltaP","RFpExt"]:
        m[k] = "<0.001" if m[k].startswith("$") else "=" + m[k]
    return "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items())


LABEL = {"age": "Age", "male": "Male sex", "weight": "Weight", "hours_icu_to_t0": "ICU admission to T0",
         "mv": "Invasive ventilation by L", "vaso": "Vasopressor by L",
         "creat": "Creatinine", "bun": "BUN", "pot": "Potassium", "ph": "pH", "bicarb": "Bicarbonate",
         "lactate": "Lactate", "uo": "Urine output", "bun_creat_ratio_k2": "BUN/creatinine ratio, k2"}


def feature_label(f):
    if f in LABEL:
        return LABEL[f]
    lab, suffix = f.rsplit("_", 1)
    return f"{LABEL[lab]}, " + {"k1": "k1", "k2": "k2", "change": "change k1 to k2"}[suffix]


def table_shift(shift, chosen):
    rows = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
            r" & \multicolumn{2}{l}{Missing (\%)} & \multicolumn{2}{l}{Univariable AUC\textsuperscript{a}} \\",
            r"Predictor & MIMIC-IV & eICU-CRD & MIMIC-IV & eICU-CRD \\", r"\midrule"]
    for f in common.FEATURES:
        m, e = shift["MIMIC-IV"][f], shift["eICU"][f]
        label = feature_label(f) + (r"\textsuperscript{*}" if f in chosen else "")
        rows.append(f"{label} & {100 * m['missing']:.0f} & {100 * e['missing']:.0f} & {f3(m['auc'])} & {f3(e['auc'])} \\\\")
    rows += [r"\botrule", r"\end{tabular}"]
    return "\n".join(rows)


def table_config():
    import model
    rows = [r"\begin{tabular}{@{}p{3.2cm}p{9.8cm}@{}}", r"\toprule", r"Component & Setting \\", r"\midrule"]
    for name in model.BASE_NAMES:
        est = model.base_estimator(name, 1.0)
        keep = {"lgb": ["n_estimators", "max_depth", "min_child_samples", "colsample_bytree", "subsample", "subsample_freq", "reg_alpha", "reg_lambda"],
                "xgb": ["n_estimators", "max_depth", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda", "min_child_weight"],
                "rf": ["n_estimators", "max_depth", "min_samples_leaf"],
                "catboost": ["depth", "iterations", "learning_rate", "l2_leaf_reg"],
                "extra_trees": ["n_estimators", "max_depth", "min_samples_leaf", "class_weight"]}[name]
        params = est.get_params()
        txt = ", ".join(f"{k.replace('_', '\\_')}={params[k]}" for k in keep)
        rows.append(f"{NAMES[name]} & {txt} \\\\")
    rows += [f"Class weighting & positive-class weight $\\min(n_0/n_1 \\times {model.COST_RATIO}, 10)$ for LightGBM and XGBoost; "
             f"class weight 1:{model.COST_RATIO} for random forest; balanced for CatBoost and extra trees \\\\",
             r"Meta-learner & logistic regression, L2 penalty, $C=0.5$, class-balanced; inputs are 5-fold out-of-fold predicted probabilities of the five learners \\",
             f"Reweighting & auxiliary logistic regression on k2 BUN, pH, potassium, urine output, lactate and bicarbonate; outcome-based weights; "
             f"zero weight outside $\\hat e \\in [{model.TRIM[0]}, {model.TRIM[1]}]$; meta-learner only \\\\",
             r"Missing values & not imputed for tree learners; median imputation with missing indicators for logistic regression and the multilayer perceptron; median imputation for the auxiliary model \\",
             r"Recalibration and threshold & logistic (Platt) recalibration and Youden threshold, both fitted on development out-of-fold predictions \\",
             f"Random seed & {common.SEED} \\\\", r"\botrule", r"\end{tabular}"]
    return "\n".join(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_l, sec, rec = R("main_landmark.json"), R("secondary_landmark.json"), R("recalibration_landmark.json")
    shap, comp, onset, flow = R("shap_landmark.json"), R("competing_landmark.json"), R("main_onset.json"), R("flow_counts.json")
    files = {"table1.tex": table1(main_l), "table_performance.tex": table_perf(main_l),
             "table_models.tex": table_models(sec), "table_validation.tex": table_validation(sec, rec, onset),
             "table_subgroups.tex": table_subgroups(sec), "table_concordance.tex": table_concordance(sec),
             "table_shift.tex": table_shift(R("shift_landmark.json"),sec["top_k"]["features"]), "table_config.tex": table_config(),
             "numbers.tex": macros(main_l, sec, rec, shap, comp, onset, flow, R("shift_landmark.json"))}
    comp=R("components_landmark.json")
    rows=[r"\begin{tabular}{@{}lllll@{}}",r"\toprule",r" & \multicolumn{2}{c}{Internal} & \multicolumn{2}{c}{External} \\",
          r"Model & AUC & Difference (95\% CI) & AUC & Difference (95\% CI) \\",r"\midrule"]
    for key,label in [("full","Full stack"),("no_catboost","Without CatBoost"),("no_extra_trees","Without extra trees"),
                      ("unweighted","Without weighting"),("no_derived","Without derived predictors"),("lgb","LightGBM alone")]:
        fields=[label]
        for part in ["internal_oof","external"]:
            item=comp[key][part]
            low,high=item["difference_ci"]
            diff=f"{item['difference']:+.3f} ({low:+.3f} to {high:+.3f})"
            fields.extend([f"{item['auc']:.3f}","Reference" if key=="full" else diff])
        rows.append(" & ".join(fields)+r" \\")
    files["table_components.tex"]="\n".join(rows+[r"\bottomrule",r"\end{tabular}"])
    for name, txt in files.items():
        (OUT / name).write_text(txt + "\n", encoding="utf-8")
    print("wrote", list(files))


if __name__ == "__main__":
    main()
