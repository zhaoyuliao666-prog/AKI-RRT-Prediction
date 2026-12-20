# ============================================
# eICU-CRD: read the input tables from PostgreSQL
# Standard eICU-CRD tables
# ============================================

library(dplyr)
library(RPostgreSQL)

# Database settings
source("../config/db_config.R")

# Connect
con <- create_eicu_connection()

message("Reading eICU-CRD tables...")

# 1. Patients
message("Reading patient...")
patient <- dbGetQuery(con, "SELECT * FROM patient")

# 1.1 Weight
message("Reading patient (weight)...")
patient_weight <- dbGetQuery(con, "
  SELECT patientunitstayid, 
         admissionweight as weight,
         admissionheight as height
  FROM patient
  WHERE admissionweight IS NOT NULL AND admissionweight > 0
")

# 2. Laboratory: creatinine
message("Reading lab (creatinine)...")
lab_creatinine <- dbGetQuery(con, "
  SELECT patientunitstayid, labresultoffset, labname, labresult
  FROM lab
  WHERE LOWER(labname) LIKE '%creatinine%'
    AND labresult IS NOT NULL
  ORDER BY patientunitstayid, labresultoffset
")

# 2.1 BUN
message("Reading lab (BUN)...")
lab_bun <- dbGetQuery(con, "
  SELECT patientunitstayid, labresultoffset, labresult as bun
  FROM lab
  WHERE LOWER(labname) LIKE '%bun%' OR LOWER(labname) LIKE '%urea nitrogen%'
  ORDER BY patientunitstayid, labresultoffset
")

# 2.2 Potassium
message("Reading lab (potassium)...")
lab_potassium <- dbGetQuery(con, "
  SELECT patientunitstayid, labresultoffset, labresult as potassium
  FROM lab
  WHERE LOWER(labname) LIKE '%potassium%'
  ORDER BY patientunitstayid, labresultoffset
")

# 2.3 pH
message("Reading lab (pH)...")
lab_ph <- dbGetQuery(con, "
  SELECT patientunitstayid, labresultoffset, labresult as ph
  FROM lab
  WHERE LOWER(labname) = 'ph' AND labresult BETWEEN 6.5 AND 8.0
  ORDER BY patientunitstayid, labresultoffset
")

# 2.4 Lactate
message("Reading lab (lactate)...")
lab_lactate <- dbGetQuery(con, "
  SELECT patientunitstayid, labresultoffset, labresult as lactate
  FROM lab
  WHERE LOWER(labname) LIKE '%lactate%' AND labresult IS NOT NULL
  ORDER BY patientunitstayid, labresultoffset
")

# 2.5 Bicarbonate (total CO2 or bicarbonate)
message("Reading lab (bicarbonate)...")
lab_bicarbonate <- dbGetQuery(con, "
  SELECT patientunitstayid, labresultoffset, labresult as bicarbonate
  FROM lab
  WHERE (LOWER(labname) LIKE '%bicarbonate%' OR LOWER(labname) LIKE '%total co2%')
    AND labresult IS NOT NULL AND labresult BETWEEN 5 AND 50
  ORDER BY patientunitstayid, labresultoffset
")

# 3. Urine output
message("Reading intakeoutput (urine output)...")
urine_output <- dbGetQuery(con, "
  SELECT patientunitstayid, intakeoutputoffset, cellpath, cellvaluenumeric
  FROM intakeoutput
  WHERE LOWER(cellpath) LIKE '%urine%' 
    OR LOWER(cellpath) LIKE '%output%'
  ORDER BY patientunitstayid, intakeoutputoffset
")

# 4. Diagnoses (AKI/ESRD)
message("Reading diagnosis (AKI/ESRD)...")
diagnosis_aki <- dbGetQuery(con, "
  SELECT patientunitstayid, diagnosisoffset, diagnosisstring, icd9code
  FROM diagnosis
  WHERE LOWER(diagnosisstring) LIKE '%renal%'
     OR LOWER(diagnosisstring) LIKE '%kidney%'
     OR LOWER(diagnosisstring) LIKE '%aki%'
     OR icd9code IN ('5856', '5859', '584', '584.5', '584.6', '584.7', '584.8', '584.9')
  ORDER BY patientunitstayid, diagnosisoffset
")

# 5. Treatments (RRT)
message("Reading treatment (RRT)...")
treatment_rrt <- dbGetQuery(con, "
  SELECT patientunitstayid, treatmentoffset, treatmentstring
  FROM treatment
  WHERE LOWER(treatmentstring) LIKE '%dialysis%'
     OR LOWER(treatmentstring) LIKE '%hemodialysis%'
     OR LOWER(treatmentstring) LIKE '%hemofiltration%'
     OR LOWER(treatmentstring) LIKE '%crrt%'
     OR LOWER(treatmentstring) LIKE '%cvvh%'
     OR LOWER(treatmentstring) LIKE '%renal replacement%'
  ORDER BY patientunitstayid, treatmentoffset
")

# 6. APACHE scores
message("Reading apachepatientresult...")
apache <- dbGetQuery(con, "SELECT * FROM apachepatientresult")

# 7. Medications (immunosuppressants and vasoactive agents)
message("Reading medication (immunosuppressants and vasoactive agents)...")
medication <- dbGetQuery(con, "
  SELECT patientunitstayid, drugstartoffset, drugstopoffset, drugname, drughiclseqno
  FROM medication
  WHERE LOWER(drugname) LIKE '%immunosuppress%'
     OR LOWER(drugname) LIKE '%steroid%'
     OR LOWER(drugname) LIKE '%predniso%'
     OR LOWER(drugname) LIKE '%norepinephrine%'
     OR LOWER(drugname) LIKE '%levophed%'
     OR LOWER(drugname) LIKE '%epinephrine%'
     OR LOWER(drugname) LIKE '%adrenalin%'
     OR LOWER(drugname) LIKE '%dopamine%'
     OR LOWER(drugname) LIKE '%vasopressin%'
     OR LOWER(drugname) LIKE '%dobutamine%'
     OR LOWER(drugname) LIKE '%phenylephrine%'
     OR LOWER(drugname) LIKE '%milrinone%'
  ORDER BY patientunitstayid, drugstartoffset
")

# 8. Ventilation: any patient with a respiratory charting record (patient IDs only)
message("Reading respiratorycharting (patient IDs)...")
ventilation <- dbGetQuery(con, "
  SELECT DISTINCT patientunitstayid
  FROM respiratorycharting
")
ventilation$respchartoffset <- 0  # placeholder

# Add patients with a respiratory care record
message("Reading respiratorycare...")
ventilation_care <- dbGetQuery(con, "
  SELECT DISTINCT patientunitstayid
  FROM respiratorycare
")
ventilation_care$respchartoffset <- 0

# Combine
ventilation <- rbind(ventilation, ventilation_care) %>%
  distinct(patientunitstayid)

message("Tables loaded")
message(paste0("patient: ", nrow(patient), " rows"))
message(paste0("patient_weight: ", nrow(patient_weight), " rows"))
message(paste0("lab_creatinine: ", nrow(lab_creatinine), " rows"))
message(paste0("treatment_rrt: ", nrow(treatment_rrt), " rows"))
message(paste0("apache: ", nrow(apache), " rows"))

# Close the connection
dbDisconnect(con)
message("Connection closed")

