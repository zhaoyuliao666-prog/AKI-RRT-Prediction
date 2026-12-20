# E-values for crude associations of key predictors with the outcome
import os
import sys
import json
import numpy as np
import pandas as pd

_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fusion_train_validate import load_and_prepare, fuse_and_split, TARGET  # noqa: E402

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "e_value_results.json")


def risk_ratio_ci(exposed_events, exposed_n, unexposed_events, unexposed_n, alpha=0.05):
    # Katz log-method 95% CI for a risk ratio (Katz et al., 1978)
    from scipy.stats import norm

    p1 = exposed_events / exposed_n
    p0 = unexposed_events / unexposed_n
    if exposed_events == 0 or unexposed_events == 0:
        raise ValueError("Zero cell: Katz log CI needs a continuity correction or an exact method")
    rr = p1 / p0
    se_log_rr = np.sqrt(
        (1.0 / exposed_events) - (1.0 / exposed_n) + (1.0 / unexposed_events) - (1.0 / unexposed_n)
    )
    z = norm.ppf(1 - alpha / 2)
    log_rr = np.log(rr)
    lo = np.exp(log_rr - z * se_log_rr)
    hi = np.exp(log_rr + z * se_log_rr)
    return rr, lo, hi, se_log_rr


def e_value(rr):
    # VanderWeele & Ding (2017) E-value for a risk ratio
    if rr is None or np.isnan(rr):
        return np.nan
    if rr < 1:
        rr = 1.0 / rr
    if rr == 1:
        return 1.0
    return rr + np.sqrt(rr * (rr - 1))


def e_value_for_association(point_rr, ci_lo, ci_hi):
    # E-values for the point estimate and the CI limit closer to 1
    e_point = e_value(point_rr)
    if point_rr >= 1:
        conservative_bound = ci_lo
        if conservative_bound <= 1:
            e_ci = 1.0
        else:
            e_ci = e_value(conservative_bound)
    else:
        conservative_bound = ci_hi
        if conservative_bound >= 1:
            e_ci = 1.0
        else:
            e_ci = e_value(conservative_bound)
    return e_point, e_ci, conservative_bound


def analyze_binary_predictor(df, predictor_col, outcome_col, label):
    d = df[[predictor_col, outcome_col]].dropna()
    exposed = d[d[predictor_col] == 1]
    unexposed = d[d[predictor_col] == 0]
    exposed_events = int(exposed[outcome_col].sum())
    exposed_n = int(len(exposed))
    unexposed_events = int(unexposed[outcome_col].sum())
    unexposed_n = int(len(unexposed))

    if exposed_n == 0 or unexposed_n == 0 or exposed_events == 0 or unexposed_events == 0:
        return {
            "label": label, "predictor": predictor_col, "error": "empty or zero-event cell",
            "exposed_n": exposed_n, "unexposed_n": unexposed_n,
            "exposed_events": exposed_events, "unexposed_events": unexposed_events,
        }

    rr, lo, hi, se = risk_ratio_ci(exposed_events, exposed_n, unexposed_events, unexposed_n)
    e_point, e_ci, conservative_bound = e_value_for_association(rr, lo, hi)

    result = {
        "label": label,
        "predictor": predictor_col,
        "outcome": outcome_col,
        "exposed_n": exposed_n,
        "unexposed_n": unexposed_n,
        "exposed_event_rate": round(exposed_events / exposed_n, 4),
        "unexposed_event_rate": round(unexposed_events / unexposed_n, 4),
        "risk_ratio": round(float(rr), 4),
        "rr_95ci": [round(float(lo), 4), round(float(hi), 4)],
        "e_value_point": round(float(e_point), 4),
        "e_value_ci_conservative": round(float(e_ci), 4),
        "conservative_bound_used": round(float(conservative_bound), 4),
    }
    return result


def main():
    print("=" * 70)
    print("E-value analysis")
    print("=" * 70)

    mimic, eicu = load_and_prepare()
    train_df, test_df, val_df, eicu_external = fuse_and_split(mimic, eicu)

    # Fused development cohort = train + validation + test
    dev_df = pd.concat([train_df, test_df, val_df], ignore_index=True)
    print(f"\nDevelopment cohort: {len(dev_df)} stays (expected 7086)")

    # Flags oliguria_k2, anuria_k2, acidosis_k2 and hyperk_k2 come from add_derived_features,
    # called in load_and_prepare()
    predictors = [
        ("oliguria_k2", "Severe oliguria (uo_k2 < 0.5 mL/kg/h)"),
        ("anuria_k2", "Anuria (uo_k2 < 0.05 mL/kg/h)"),
        ("acidosis_k2", "Severe acidosis (pH_k2 < 7.2)"),
        ("hyperk_k2", "Hyperkalaemia (K+_k2 > 5.5)"),
    ]

    results = {}
    for col, label in predictors:
        if col not in dev_df.columns:
            print(f"  Skipped {col}: column missing")
            continue
        r = analyze_binary_predictor(dev_df, col, TARGET, label)
        results[col] = r
        if "error" in r:
            print(f"\n[{label}] {r['error']}")
            continue
        print(f"\n[{label}]")
        print(f"  Exposed (n={r['exposed_n']}): RRT rate = {r['exposed_event_rate']:.1%}")
        print(f"  Unexposed (n={r['unexposed_n']}): RRT rate = {r['unexposed_event_rate']:.1%}")
        print(f"  Risk ratio = {r['risk_ratio']:.2f} (95% CI {r['rr_95ci'][0]:.2f}-{r['rr_95ci'][1]:.2f})")
        print(f"  E-value (point) = {r['e_value_point']:.2f}")
        print(f"  E-value (CI, RR bound = {r['conservative_bound_used']:.2f}) = {r['e_value_ci_conservative']:.2f}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "cohort_n": len(dev_df),
            "note": (
                "Crude risk ratios from the fused development cohort (train + validation + test). "
                "The E-value is the minimum strength of association an unmeasured confounder "
                "would need with both predictor and outcome to explain away the observed association "
                "(VanderWeele and Ding, 2017)."
            ),
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {OUTPUT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
