# Weighted stacking for RRT prediction in stage 3 AKI

Code for the manuscript "Weighted Machine Learning for RRT Prediction in Acute Kidney
Injury: Development, Validation, and Clinical Decision Support".

The model predicts initiation of renal replacement therapy (RRT) within 24 hours of
KDIGO stage 3 onset in ICU patients, using MIMIC-IV and eICU-CRD.

## Layout

```
main_analysis/              Main analysis (reported AUC 0.894 internal test, 0.807 held-out eICU)
  1_mimic_preprocessing/    MIMIC-IV extraction and preprocessing (R, PostgreSQL)
  2_eicu_preprocessing/     eICU-CRD extraction and preprocessing (R, PostgreSQL)
  scripts/                  Training and validation, baselines, ablations, robustness
    fusion_results/         Aggregate results (JSON)
  secondary_analyses/       Bootstrap CIs, E-values, overlap trimming, SHAP, model-selection checks
  revision_checks/          Checks added in revision; they rescore the saved model (no retraining)
revision/                   Prediction-time analyses (landmark and onset designs)
```

## Data

MIMIC-IV v3.1 and eICU-CRD v2.0 are available from PhysioNet to credentialed users.
This repository contains no patient-level data, no trained models and no patient-level
predictions. Scripts that write patient-level files name them `*_local_only*`; keep them local.

## Requirements

- Python 3.14 with the packages in `requirements.txt`
- R 4.5 with `RPostgreSQL`, `dplyr` and `survival`
- PostgreSQL with MIMIC-IV (database `MIMIC`, including the `mimiciv_derived` concepts)
  and eICU-CRD (database `eICU`)

Connection settings come from environment variables: `PGPASSWORD` (required), and
`PGHOST`, `PGPORT`, `PGUSER`, `MIMIC_DBNAME`, `EICU_DBNAME` for `revision/`.
`main_analysis/1_mimic_preprocessing/db_setup/` holds the SQL that creates the views used
by the MIMIC-IV extraction.

## Main analysis

```
cd main_analysis/1_mimic_preprocessing/scripts && Rscript run_preprocessing.R
cd main_analysis/2_eicu_preprocessing/scripts && Rscript run_preprocessing.R
python main_analysis/scripts/fusion_train_validate.py
```

The preprocessing writes `main_analysis/data/*.csv`; training writes the model and
`eval_results.json` to `main_analysis/scripts/fusion_results/`. On Windows,
`main_analysis/scripts/run_pipeline.bat` runs all three steps.

The other scripts in `scripts/`, `secondary_analyses/` and `revision_checks/` reuse the
saved model and the same split; run them from the repository root with `python <path>`.

## Prediction-time analyses

```
python revision/cohort_mimic.py
python revision/cohort_eicu.py
python revision/run_main.py --design landmark
python revision/run_main.py --design onset
python revision/run_secondary.py
python revision/verify_run.py
```

`revision/results/` holds the aggregate results; `revision/results/frozen/*/manifest.json`
records the SHA-256 of the data and code (`sha256_as_run`: the code files as run; the released
files differ from them only in comments). Unit tests: `pytest revision/tests`.

## License

MIT (see LICENSE).
