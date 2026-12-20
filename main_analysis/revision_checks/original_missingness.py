# Missingness of the 23 base predictors in the original analysis, by source
from pathlib import Path
import json
import sys

import pandas as pd

def _find_root():
    # Project root: the first parent folder that contains scripts/fusion_train_validate.py
    for p in Path(__file__).resolve().parents:
        if (p / "scripts" / "fusion_train_validate.py").exists():
            return p
    raise FileNotFoundError("scripts/fusion_train_validate.py not found above this script")


ROOT = _find_root()
sys.path.insert(0, str(ROOT / "scripts"))
import fusion_train_validate as old                  # noqa: E402  (original code, read-only)

HERE = Path(__file__).resolve().parent / "results"

LABEL = {
    "admission_age": ("Age", "admission"), "gender": ("Sex", "admission"), "weight": ("Weight", "k1"),
    "sofa_24hours": ("SOFA", "first ICU day\\textsuperscript{a}"), "aki_stage": ("AKI stage", "T0"),
    "aki_stage_creat": ("AKI stage, creatinine", "T0"), "aki_stage_uo": ("AKI stage, urine output", "T0"),
    "creat": ("Creatinine", "T0"), "uo_rt_6hr": ("Urine output, 6 h", "T0"),
    "uo_rt_12hr": ("Urine output, 12 h", "T0"), "uo_rt_24hr": ("Urine output, 24 h", "T0"),
    "uo_k1": ("Urine output", "k1"), "bun_k1": ("BUN", "k1\\textsuperscript{b}"),
    "pot_k1": ("Potassium", "k1\\textsuperscript{b}"), "ph_k1": ("pH", "k1\\textsuperscript{b}"),
    "creat_k1": ("Creatinine", "k1"), "uo_k2": ("Urine output", "k2"), "bun_k2": ("BUN", "k2"),
    "pot_k2": ("Potassium", "k2"), "ph_k2": ("pH", "k2"), "creat_k2": ("Creatinine", "k2"),
    "lactate_k2": ("Lactate", "k2"), "bicarbonate_k2": ("Bicarbonate", "k2"),
}
RULE = {"bun_k2": "k1 value, else 0", "pot_k2": "k1 value, else 0", "ph_k2": "k1 value, else 0",
        "lactate_k2": "k1 value, else 2.0", "bicarbonate_k2": "k1 value, else 22"}


def main():
    m = pd.read_csv(old.MIMIC_PATH)
    e = pd.read_csv(old.EICU_PATH).drop_duplicates(subset=["patientunitstayid"], keep="first")
    raw = {"MIMIC": m, "eICU": e}
    filled = {k: old.align_columns(v.copy(), "mimic" if k == "MIMIC" else "eicu") for k, v in raw.items()}
    res, rows = {}, []
    for c in old.BASE_FEATURES:
        r = {}
        for k, d in raw.items():
            miss = d[c].isna() if c in d.columns else pd.Series(True, index=d.index)
            # set to zero = still missing after the k1 carry-forward / constants
            if c in RULE:
                base = c.replace("_k2", "_k1")
                still = miss & (d[base].isna() if base in d.columns else True)
                if c in ("lactate_k2", "bicarbonate_k2"):
                    still = still & False          # constants, never zero
            else:
                still = miss
            r[k] = {"missing": round(100 * miss.mean(), 1), "zero": round(100 * still.mean(), 1)}
        res[c] = r
        name, win = LABEL[c]
        f = lambda x: f"{x:.1f}" if x else "0"
        rows.append(f"{name} & {win} & {f(r['MIMIC']['missing'])} & {f(r['eICU']['missing'])} & "
                    f"{RULE.get(c, '0')} & {f(r['MIMIC']['zero'])} & {f(r['eICU']['zero'])} \\\\")
    res["n"] = {k: int(len(v)) for k, v in raw.items()}
    tex = ["\\begin{tabular}{@{}llrrlrr@{}}", "\\toprule",
           " & & \\multicolumn{2}{l}{Missing (\\%)} & & \\multicolumn{2}{l}{Set to 0 (\\%)} \\\\",
           "Predictor & Time & MIMIC-IV & eICU-CRD & Filled with & MIMIC-IV & eICU-CRD \\\\", "\\midrule",
           *rows, "\\botrule", "\\end{tabular}"]
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / "table_missing_original.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    (HERE / "original_missingness.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(rows))
    print(res["n"])


if __name__ == "__main__":
    main()
