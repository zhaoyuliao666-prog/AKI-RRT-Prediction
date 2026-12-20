@echo off
REM Main analysis: MIMIC-IV preprocessing, eICU-CRD preprocessing, then training and validation.
REM Needs Rscript and python on PATH and PGPASSWORD set (see README.md).

echo [1/3] MIMIC-IV preprocessing...
cd /d "%~dp0\..\1_mimic_preprocessing\scripts"
Rscript run_preprocessing.R
if errorlevel 1 goto fail

echo [2/3] eICU-CRD preprocessing...
cd /d "%~dp0\..\2_eicu_preprocessing\scripts"
Rscript run_preprocessing.R
if errorlevel 1 goto fail

echo [3/3] Training and validation...
cd /d "%~dp0\.."
python scripts\fusion_train_validate.py
if errorlevel 1 goto fail

echo Done. Results are in scripts\fusion_results\
exit /b 0

:fail
echo Failed.
exit /b 1
