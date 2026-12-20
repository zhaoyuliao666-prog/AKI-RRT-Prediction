# Counterfactual recourse for high-risk patients; the bounds are illustrative, not clinical targets
import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import differential_evolution

_SCRIPTS_DIR = next(str(q / "scripts") for q in __import__("pathlib").Path(__file__).resolve().parents if (q / "scripts" / "fusion_train_validate.py").is_file())
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fusion_train_validate import (  # noqa: E402
    load_and_prepare, fuse_and_split, leakage_safe_impute, add_derived_features,
    IPWStackingClassifier, TARGET, OUTPUT_DIR, BASE_FEATURES, DERIVED_FEATURES,
)

# fusion_stacking.pkl was pickled with IPWStackingClassifier in __main__;
# register the class there so joblib.load can find it
import __main__ as _main_mod  # noqa: E402
_main_mod.IPWStackingClassifier = IPWStackingClassifier

CKPT_PATH = os.path.join(OUTPUT_DIR, "fusion_stacking.pkl")
RESULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "actionable_recourse_results.json")

# ----------------------------------------------------------------------------
# Assumed direction and maximum change within the decision window (illustrative)
# Each bound is (min delta, max delta), in one clinically meaningful direction
# ----------------------------------------------------------------------------
ACTIONABLE_BOUNDS = {
    "uo_k2":          (0.0, 1.0),   # urine output: up to +1.0 mL/kg/h
    "ph_k2":          (0.0, 0.10),  # pH: up to +0.10
    "bicarbonate_k2": (0.0, 4.0),   # bicarbonate: up to +4 mEq/L
    "pot_k2":         (-1.5, 0.0),  # potassium: down to -1.5 mEq/L
    "lactate_k2":     (-1.0, 0.0),  # lactate: down to -1.0 mmol/L
}
# Relative difficulty weights (illustrative, not a validated cost function)
DIFFICULTY_WEIGHT = {
    "uo_k2": 1.0, "ph_k2": 2.0, "bicarbonate_k2": 1.2, "pot_k2": 0.8, "lactate_k2": 1.0,
}
ACTIONABLE_KEYS = list(ACTIONABLE_BOUNDS.keys())
PS_K2_COLS = ["bun_k2", "ph_k2", "pot_k2", "uo_k2", "lactate_k2", "bicarbonate_k2"]


def load_checkpoint():
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(
            f"{CKPT_PATH} not found; run python scripts/fusion_train_validate.py first"
        )
    return joblib.load(CKPT_PATH)


def apply_deltas_batch_and_predict(base_row: pd.Series, keys: list, delta_matrix: np.ndarray, ckpt: dict) -> np.ndarray:
    # Apply the candidate changes and predict the risk for all candidates at once
    n = delta_matrix.shape[0]
    rows = pd.DataFrame([base_row.copy() for _ in range(n)]).reset_index(drop=True)
    for j, key in enumerate(keys):
        rows[key] = rows[key].astype(float).values + delta_matrix[:, j]

    rows = add_derived_features(rows)  # same derived predictors as in training

    ps_models = ckpt["ps_models"]
    if "k2" in ps_models:
        m2, cols2 = ps_models["k2"]
        cols2_present = [c for c in cols2 if c in rows.columns]
        rows["ps_k2"] = m2.predict_proba(rows[cols2_present].fillna(0))[:, 1]
    # Inputs of ps_k1 (bun_k1, ph_k1, pot_k1) are not perturbed

    features = ckpt["features"]
    scaler = ckpt["scaler"]
    model = ckpt["model"]
    X = rows[features].fillna(0)
    X_scaled = pd.DataFrame(scaler.transform(X), columns=features, index=X.index)
    proba = model.predict_proba(X_scaled)[:, 1]
    return proba


def apply_deltas_and_predict(base_row: pd.Series, deltas: dict, ckpt: dict) -> float:
    # Single candidate (n_candidates = 1), using the batch version
    keys = list(deltas.keys())
    delta_matrix = np.array([[deltas[k] for k in keys]])
    return float(apply_deltas_batch_and_predict(base_row, keys, delta_matrix, ckpt)[0])


def _cost_vec(keys, delta_matrix):
    cost = np.zeros(delta_matrix.shape[0])
    for j, k in enumerate(keys):
        span = max(abs(ACTIONABLE_BOUNDS[k][0]), abs(ACTIONABLE_BOUNDS[k][1]), 1e-6)
        cost += DIFFICULTY_WEIGHT[k] * np.abs(delta_matrix[:, j]) / span
    return cost


def search_single(base_row, ckpt, threshold, n_grid=25):
    # One variable: grid search over each variable in one batch
    best = None
    for key in ACTIONABLE_KEYS:
        lo, hi = ACTIONABLE_BOUNDS[key]
        grid = np.linspace(lo, hi, n_grid)
        grid = grid[grid != 0]
        delta_matrix = grid.reshape(-1, 1)
        proba = apply_deltas_batch_and_predict(base_row, [key], delta_matrix, ckpt)
        span = max(abs(lo), abs(hi), 1e-6)
        cost = DIFFICULTY_WEIGHT[key] * np.abs(grid) / span
        feasible_mask = proba < threshold
        if feasible_mask.any():
            # grid sorted by size; take the smallest feasible change
            idx = np.where(feasible_mask)[0]
            best_idx = idx[np.argmin(cost[idx])]
            cand = {
                "features_changed": [key],
                "deltas": {key: float(grid[best_idx])},
                "cost": float(cost[best_idx]),
                "proba": float(proba[best_idx]),
            }
            if best is None or cand["cost"] < best["cost"]:
                best = cand
    return best


def search_subset(base_row, ckpt, threshold, keys, seed=42):
    # All variables: vectorized differential evolution
    bounds = [ACTIONABLE_BOUNDS[k] for k in keys]

    def objective(delta_matrix_T):
        # scipy vectorized=True passes shape (n_params, n_candidates)
        dm = delta_matrix_T.T  # -> (n_candidates, n_params)
        proba = apply_deltas_batch_and_predict(base_row, keys, dm, ckpt)
        cost = _cost_vec(keys, dm)
        penalty = 2000.0 * np.maximum(0.0, proba - (threshold - 1e-4))
        return cost + penalty

    # vectorized=True with updating='deferred': the whole population is evaluated once per generation.
    # polish=False: tree-model predictions are piecewise constant, so gradient polishing does not help.
    result = differential_evolution(
        objective, bounds, seed=seed, maxiter=25, popsize=10, tol=1e-2,
        polish=False, vectorized=True, updating="deferred", disp=False,
    )
    deltas = {k: float(v) for k, v in zip(keys, result.x)}
    proba = apply_deltas_and_predict(base_row, deltas, ckpt)
    if proba >= threshold:
        return None  # no feasible solution within the bounds
    cost = float(_cost_vec(keys, np.array([result.x]))[0])
    return {"features_changed": list(keys), "deltas": deltas, "cost": cost, "proba": float(proba)}


def extreme_point_feasible(base_row, ckpt, threshold):
    # Quick check: does the risk fall below the threshold with every variable at its bound?
    extreme_deltas = {k: (lo if abs(lo) > abs(hi) else hi) for k, (lo, hi) in ACTIONABLE_BOUNDS.items()}
    proba = apply_deltas_and_predict(base_row, extreme_deltas, ckpt)
    return proba < threshold


def find_recourse(base_row, ckpt, threshold, max_cardinality=3):
    # Return the sparsest feasible solution; add variables only when needed
    if not extreme_point_feasible(base_row, ckpt, threshold):
        return None  # pre-screen: even the maximal change is not enough

    single = search_single(base_row, ckpt, threshold)
    if single is not None:
        return single

    from itertools import combinations
    for card in range(2, max_cardinality + 1):
        best_this_card = None
        for combo in combinations(ACTIONABLE_KEYS, card):
            cand = search_subset(base_row, ckpt, threshold, list(combo))
            if cand is not None and (best_this_card is None or cand["cost"] < best_this_card["cost"]):
                best_this_card = cand
        if best_this_card is not None:
            return best_this_card
    return None  # no feasible counterfactual within the assumed bounds


def main():
    print("=" * 70)
    print("Actionable counterfactual recourse (dependency-consistent)")
    print("=" * 70)

    ckpt = load_checkpoint()
    threshold = ckpt.get("old_threshold", 0.59)  # operating threshold tau = 0.59
    features = ckpt["features"]
    print(f"Threshold tau={threshold}, predictors={len(features)}")

    mimic, eicu = load_and_prepare()
    train_df, test_df, val_df, eicu_external = fuse_and_split(mimic, eicu)
    all_features = BASE_FEATURES + DERIVED_FEATURES + ["ps_k1", "ps_k2"]
    train_df, test_df, val_df, eicu_external, _ = leakage_safe_impute(
        train_df, test_df, val_df, eicu_external, all_features
    )
    # Use the propensity model saved in the checkpoint (not refitted)
    ps_models = ckpt["ps_models"]
    for name, df in [("train", train_df), ("test", test_df)]:
        if "k1" in ps_models:
            m1, cols1 = ps_models["k1"]
            df["ps_k1"] = m1.predict_proba(df[cols1].fillna(0))[:, 1]
        if "k2" in ps_models:
            m2, cols2 = ps_models["k2"]
            df["ps_k2"] = m2.predict_proba(df[cols2].fillna(0))[:, 1]

    scaler = ckpt["scaler"]
    model = ckpt["model"]
    X_test = test_df[features].fillna(0)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=features, index=X_test.index)
    proba_test = model.predict_proba(X_test_s)[:, 1]
    test_df = test_df.reset_index(drop=True)
    high_risk_idx = np.where(proba_test >= threshold)[0]
    print(f"High-risk (>= tau) patients in the internal test set: {len(high_risk_idx)} / {len(test_df)}")

    rng = np.random.RandomState(42)
    sample_size = min(100, len(high_risk_idx))
    sample_idx = rng.choice(high_risk_idx, size=sample_size, replace=False)
    print(f"Searching {sample_size} sampled high-risk patients (differential evolution; may take minutes)...")

    import time
    t0 = time.time()
    outcomes = []
    for i, idx in enumerate(sample_idx):
        row = test_df.loc[idx]
        rec = find_recourse(row, ckpt, threshold)
        outcomes.append({
            "index": int(idx),
            "baseline_proba": float(proba_test[idx]),
            "feasible": rec is not None,
            "n_features_changed": len(rec["features_changed"]) if rec else None,
            "features_changed": rec["features_changed"] if rec else None,
            "deltas": rec["deltas"] if rec else None,
            "cost": rec["cost"] if rec else None,
            "new_proba": rec["proba"] if rec else None,
        })
        if (i + 1) % 5 == 0:
            elapsed = time.time() - t0
            print(f"  Done {i+1}/{sample_size}, {elapsed:.1f}s elapsed, about {elapsed/(i+1)*sample_size:.1f}s in total")

    feasible = [o for o in outcomes if o["feasible"]]
    n_feasible = len(feasible)
    summary = {
        "threshold": threshold,
        "n_high_risk_total": int(len(high_risk_idx)),
        "n_sampled": sample_size,
        "n_feasible": n_feasible,
        "feasible_rate": round(n_feasible / sample_size, 4) if sample_size else None,
        "median_n_features_changed": float(np.median([o["n_features_changed"] for o in feasible])) if feasible else None,
        "median_cost": float(np.median([o["cost"] for o in feasible])) if feasible else None,
        "feature_change_frequency": {},
    }
    if feasible:
        from collections import Counter
        counter = Counter()
        for o in feasible:
            for f in o["features_changed"]:
                counter[f] += 1
        summary["feature_change_frequency"] = {k: v / n_feasible for k, v in counter.items()}

    print("\n" + "-" * 70)
    print("Summary")
    print("-" * 70)
    print(f"  Within the assumed bounds, {summary['feasible_rate']*100:.1f}% of high-risk patients have a feasible counterfactual"
          f" ({n_feasible}/{sample_size})")
    if feasible:
        print(f"  Median number of changed variables: {summary['median_n_features_changed']:.0f}")
        print(f"  Share of solutions using each variable: {summary['feature_change_frequency']}")

    # Three example cases (fewest changed variables)
    examples = sorted(feasible, key=lambda o: (o["n_features_changed"], o["cost"]))[:3]

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "summary": summary,
            "assumptions": {
                "actionable_bounds": ACTIONABLE_BOUNDS,
                "difficulty_weights": DIFFICULTY_WEIGHT,
                "note": "Bounds and weights are illustrative assumptions, not clinically validated.",
            },
            "examples": examples,
            "all_outcomes": outcomes,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {RESULT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
