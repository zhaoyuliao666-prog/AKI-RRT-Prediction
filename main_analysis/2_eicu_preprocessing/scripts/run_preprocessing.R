# ============================================
# eICU-CRD preprocessing (units aligned with MIMIC-IV)
# T0 = first KDIGO stage 3 time (creatinine); k2 = 0-24 h after T0; outcome a1 = RRT within 24 h of T0
# ============================================

# 1. Load tables
source("load_from_database.R")

message("\nPreprocessing eICU-CRD...")

# 2. Age (stored as text in eICU-CRD)
patient <- patient %>%
  mutate(
    admission_age = case_when(
      age == "> 89" ~ 90,
      TRUE ~ as.numeric(age)
    )
  )

# Age >= 18 years
age_eligible <- patient %>% 
  filter(admission_age >= 18) %>%
  select(patientunitstayid, patienthealthsystemstayid, admission_age, gender, ethnicity, 
         hospitaladmittime24, unitdischargeoffset, hospitaldischargestatus)

message(paste0("Age >= 18: ", nrow(age_eligible)))

# 3. ESRD codes. Note: eICU icd9code values look like '585.6, N18.6', so this filter matches no patient
esrd_patients <- diagnosis_aki %>%
  filter(icd9code %in% c('5856', '5859')) %>%
  distinct(patientunitstayid)

message(paste0("ESRD patients: ", nrow(esrd_patients)))

# 4. KDIGO stage from creatinine
# Creatinine values > 20 are taken as umol/L and converted to mg/dL
kdigo_stages <- lab_creatinine %>%
  # Unit conversion: > 20 assumed umol/L
  mutate(
    labresult_mgdl = case_when(
      labresult > 20 ~ labresult / 88.4,  # μmol/L -> mg/dL
      TRUE ~ labresult
    )
  ) %>%
  group_by(patientunitstayid) %>%
  arrange(labresultoffset) %>%
  mutate(
    baseline_creat = first(labresult_mgdl),
    creat_increase = labresult_mgdl - baseline_creat,
    creat_fold = labresult_mgdl / baseline_creat
  ) %>%
  mutate(
    # Stage 3: creatinine >= 4.0 mg/dL or 3 x baseline
    aki_stage_creat = case_when(
      labresult_mgdl >= 4.0 | creat_fold >= 3.0 ~ 3,
      labresult_mgdl >= 3.0 | creat_fold >= 2.0 ~ 2,
      creat_increase >= 0.3 | creat_fold >= 1.5 ~ 1,
      TRUE ~ 0
    )
  ) %>%
  filter(aki_stage_creat == 3) %>%
  slice(1) %>%  # first stage 3 event per patient
  ungroup() %>%
  select(patientunitstayid, labresultoffset, labresult_mgdl, aki_stage_creat) %>%
  rename(kdigo3_offset = labresultoffset, kdigo3_creat = labresult_mgdl)

message(paste0("KDIGO stage 3: ", nrow(kdigo_stages)))

# 5. Combine criteria (age, no ESRD, stage 3)
eligible_patients <- age_eligible %>%
  filter(!patientunitstayid %in% esrd_patients$patientunitstayid,
         patientunitstayid %in% kdigo_stages$patientunitstayid) %>%
  left_join(kdigo_stages, by = "patientunitstayid")

message(paste0("Age + no ESRD + stage 3: ", nrow(eligible_patients)))

# 6. Ventilation or vasoactive agent at any time in the ICU stay

# Any respiratory charting or care record
vent_eligible <- ventilation %>%
  filter(patientunitstayid %in% eligible_patients$patientunitstayid) %>%
  distinct(patientunitstayid)
message(paste0("Ventilation: ", nrow(vent_eligible)))

# Any vasoactive agent
vaso_eligible <- medication %>%
  filter(grepl("norepinephrine|levophed|epinephrine|adrenalin|dopamine|vasopressin|dobutamine|phenylephrine|milrinone", 
               tolower(drugname))) %>%
  filter(patientunitstayid %in% eligible_patients$patientunitstayid) %>%
  distinct(patientunitstayid)
message(paste0("Vasoactive agent: ", nrow(vaso_eligible)))

# Either criterion
eligible_patients2 <- eligible_patients %>%
  filter(patientunitstayid %in% vent_eligible$patientunitstayid | 
         patientunitstayid %in% vaso_eligible$patientunitstayid)

message(paste0("+ ventilation or vasoactive agent: ", nrow(eligible_patients2)))

# 7. One ICU stay per patient (first)
eligible_patients3 <- eligible_patients2 %>%
  group_by(patienthealthsystemstayid) %>%
  arrange(patientunitstayid) %>%
  slice(1) %>%
  ungroup()

message(paste0("After de-duplication: ", nrow(eligible_patients3)))

# 8. Exclude patients with RRT before T0
rrt_before_kdigo3 <- treatment_rrt %>%
  inner_join(eligible_patients3 %>% select(patientunitstayid, kdigo3_offset), 
             by = "patientunitstayid") %>%
  filter(treatmentoffset < kdigo3_offset) %>%
  distinct(patientunitstayid)

eligible_patients4 <- eligible_patients3 %>%
  filter(!patientunitstayid %in% rrt_before_kdigo3$patientunitstayid)

message(paste0("Without RRT before T0: ", nrow(eligible_patients4)))

# 9. First RRT time
first_rrt <- treatment_rrt %>%
  group_by(patientunitstayid) %>%
  arrange(treatmentoffset) %>%
  slice(1) %>%
  ungroup() %>%
  select(patientunitstayid, treatmentoffset) %>%
  rename(rrt_offset = treatmentoffset)

# 10. Merge; hours from T0 to RRT
dat <- eligible_patients4 %>%
  left_join(first_rrt, by = "patientunitstayid") %>%
  mutate(
    aki_to_rrt_hours = (rrt_offset - kdigo3_offset) / 60,  # offsets are in minutes
    received_rrt = !is.na(rrt_offset)
  )

message(paste0("\nIncluded patients: ", nrow(dat)))
message(paste0("Any RRT: ", sum(dat$received_rrt, na.rm=TRUE)))
message(paste0("Median hours from T0 to RRT: ", 
               round(median(dat$aki_to_rrt_hours, na.rm=TRUE), 2)))

# ============================================
# 10.5 Weight
# ============================================
message("\nStep 10.5: weight...")
if(exists("patient_weight") && nrow(patient_weight) > 0) {
  dat <- dat %>% left_join(patient_weight %>% select(patientunitstayid, weight), by="patientunitstayid")
  message(paste0("With weight: ", sum(!is.na(dat$weight))))
} else {
  dat$weight <- NA
}

# Current creatinine (creat): value at T0
dat <- dat %>% mutate(creat = kdigo3_creat)

# ============================================
# 11. Snapshots k1/k2/k3
# ============================================
message("\nStep 11: snapshots...")

needed_patients <- unique(dat$patientunitstayid)

# Creatinine
creat_filtered <- lab_creatinine %>%
  filter(patientunitstayid %in% needed_patients) %>%
  mutate(
    labresult_mgdl = case_when(
      labresult > 20 ~ labresult / 88.4,
      TRUE ~ labresult
    )
  )

dat_keys <- dat %>% select(patientunitstayid, kdigo3_offset) %>% distinct()

# k1: last value at or before T0
creat_k1 <- dat_keys %>%
  left_join(creat_filtered %>% select(patientunitstayid, labresultoffset, labresult_mgdl), 
            by="patientunitstayid", relationship="many-to-many") %>%
  filter(labresultoffset <= kdigo3_offset) %>%
  group_by(patientunitstayid) %>%
  arrange(desc(labresultoffset)) %>%
  slice(1) %>%
  select(patientunitstayid, creat_k1 = labresult_mgdl) %>%
  ungroup()

dat <- dat %>% left_join(creat_k1, by="patientunitstayid")

# k2: last value 0-24 h after T0
creat_k2 <- dat_keys %>%
  left_join(creat_filtered %>% select(patientunitstayid, labresultoffset, labresult_mgdl), 
            by="patientunitstayid", relationship="many-to-many") %>%
  mutate(hours_after = (labresultoffset - kdigo3_offset) / 60) %>%
  filter(hours_after > 0, hours_after <= 24) %>%
  group_by(patientunitstayid) %>%
  arrange(desc(labresultoffset)) %>%
  slice(1) %>%
  select(patientunitstayid, creat_k2 = labresult_mgdl) %>%
  ungroup()

dat <- dat %>% left_join(creat_k2, by="patientunitstayid")

# k3: last value 24-48 h after T0 (extracted, not used by the model)
creat_k3 <- dat_keys %>%
  left_join(creat_filtered %>% select(patientunitstayid, labresultoffset, labresult_mgdl), 
            by="patientunitstayid", relationship="many-to-many") %>%
  mutate(hours_after = (labresultoffset - kdigo3_offset) / 60) %>%
  filter(hours_after > 24, hours_after <= 48) %>%
  group_by(patientunitstayid) %>%
  arrange(desc(labresultoffset)) %>%
  slice(1) %>%
  select(patientunitstayid, creat_k3 = labresult_mgdl) %>%
  ungroup()

dat <- dat %>% left_join(creat_k3, by="patientunitstayid")

message(paste0("  With creat_k1: ", sum(!is.na(dat$creat_k1))))
message(paste0("  With creat_k2: ", sum(!is.na(dat$creat_k2))))
message(paste0("  With creat_k3: ", sum(!is.na(dat$creat_k3))))

# Urine output
message("  Urine output...")
uo_filtered <- urine_output %>%
  filter(patientunitstayid %in% needed_patients)

# Urine output in mL/kg/h (as in MIMIC-IV):
# cumulative mL / weight (kg) / window (h)
dat_with_wt <- dat %>% mutate(weight_est = ifelse(is.na(weight) | weight <= 0, 70, weight))

# uo_k1: 24 h before T0
uo_k1_raw <- dat_keys %>%
  left_join(uo_filtered %>% select(patientunitstayid, intakeoutputoffset, cellvaluenumeric), 
            by="patientunitstayid", relationship="many-to-many") %>%
  filter(intakeoutputoffset <= kdigo3_offset) %>%
  group_by(patientunitstayid) %>%
  summarise(uo_ml = sum(cellvaluenumeric, na.rm=TRUE), .groups="drop")

uo_k1 <- uo_k1_raw %>%
  left_join(dat_with_wt %>% select(patientunitstayid, weight_est), by="patientunitstayid") %>%
  mutate(uo_k1 = pmin(10, pmax(0, uo_ml / weight_est / 24))) %>%
  select(patientunitstayid, uo_k1)

dat <- dat %>% left_join(uo_k1, by="patientunitstayid")
message(paste0("  With uo_k1 (mL/kg/h): ", sum(!is.na(dat$uo_k1) & dat$uo_k1 > 0)))

# uo_k2: 0-24 h after T0
uo_k2_raw <- dat_keys %>%
  left_join(uo_filtered %>% select(patientunitstayid, intakeoutputoffset, cellvaluenumeric), 
            by="patientunitstayid", relationship="many-to-many") %>%
  mutate(hours_after = (intakeoutputoffset - kdigo3_offset) / 60) %>%
  filter(hours_after > 0, hours_after <= 24) %>%
  group_by(patientunitstayid) %>%
  summarise(uo_ml = sum(cellvaluenumeric, na.rm=TRUE), .groups="drop")

uo_k2 <- uo_k2_raw %>%
  left_join(dat_with_wt %>% select(patientunitstayid, weight_est), by="patientunitstayid") %>%
  mutate(uo_k2 = pmin(10, pmax(0, uo_ml / weight_est / 24))) %>%
  select(patientunitstayid, uo_k2)

dat <- dat %>% left_join(uo_k2, by="patientunitstayid")
message(paste0("  With uo_k2 (mL/kg/h): ", sum(!is.na(dat$uo_k2) & dat$uo_k2 > 0)))

# uo_k3: 24-48 h after T0
uo_k3_raw <- dat_keys %>%
  left_join(uo_filtered %>% select(patientunitstayid, intakeoutputoffset, cellvaluenumeric), 
            by="patientunitstayid", relationship="many-to-many") %>%
  mutate(hours_after = (intakeoutputoffset - kdigo3_offset) / 60) %>%
  filter(hours_after > 24, hours_after <= 48) %>%
  group_by(patientunitstayid) %>%
  summarise(uo_ml = sum(cellvaluenumeric, na.rm=TRUE), .groups="drop")

uo_k3 <- uo_k3_raw %>%
  left_join(dat_with_wt %>% select(patientunitstayid, weight_est), by="patientunitstayid") %>%
  mutate(uo_k3 = pmin(10, pmax(0, uo_ml / weight_est / 24))) %>%
  select(patientunitstayid, uo_k3)

dat <- dat %>% left_join(uo_k3, by="patientunitstayid")
message(paste0("  With uo_k3 (mL/kg/h): ", sum(!is.na(dat$uo_k3) & dat$uo_k3 > 0)))

# Urine output rates over 6, 12 and 24 h before T0 (mL/kg/h)
uo_rt <- dat_keys %>%
  left_join(uo_filtered %>% select(patientunitstayid, intakeoutputoffset, cellvaluenumeric), 
            by="patientunitstayid", relationship="many-to-many") %>%
  mutate(hours_before = (kdigo3_offset - intakeoutputoffset) / 60) %>%
  filter(hours_before >= 0)

uo_rt_6hr <- uo_rt %>%
  filter(hours_before <= 6) %>%
  group_by(patientunitstayid) %>%
  summarise(ml_6h = sum(cellvaluenumeric, na.rm=TRUE), .groups="drop") %>%
  left_join(dat_with_wt %>% select(patientunitstayid, weight_est), by="patientunitstayid") %>%
  mutate(uo_rt_6hr = pmin(10, pmax(0, (ml_6h / 6) / weight_est))) %>%
  select(patientunitstayid, uo_rt_6hr)

uo_rt_12hr <- uo_rt %>%
  filter(hours_before <= 12) %>%
  group_by(patientunitstayid) %>%
  summarise(ml_12h = sum(cellvaluenumeric, na.rm=TRUE), .groups="drop") %>%
  left_join(dat_with_wt %>% select(patientunitstayid, weight_est), by="patientunitstayid") %>%
  mutate(uo_rt_12hr = pmin(10, pmax(0, (ml_12h / 12) / weight_est))) %>%
  select(patientunitstayid, uo_rt_12hr)

uo_rt_24hr <- uo_rt %>%
  filter(hours_before <= 24) %>%
  group_by(patientunitstayid) %>%
  summarise(ml_24h = sum(cellvaluenumeric, na.rm=TRUE), .groups="drop") %>%
  left_join(dat_with_wt %>% select(patientunitstayid, weight_est), by="patientunitstayid") %>%
  mutate(uo_rt_24hr = pmin(10, pmax(0, (ml_24h / 24) / weight_est))) %>%
  select(patientunitstayid, uo_rt_24hr)

dat <- dat %>% 
  left_join(uo_rt_6hr, by="patientunitstayid") %>%
  left_join(uo_rt_12hr, by="patientunitstayid") %>%
  left_join(uo_rt_24hr, by="patientunitstayid")

message(paste0("  With uo_rt_6/12/24hr (mL/kg/h): ", 
               sum(!is.na(dat$uo_rt_24hr) & dat$uo_rt_24hr > 0)))

# BUN
if(exists("lab_bun") && nrow(lab_bun) > 0) {
  message("  BUN...")
  lab_bun_filtered <- lab_bun %>% filter(patientunitstayid %in% needed_patients)
  
  # bun_k1
  bun_k1 <- dat_keys %>%
    left_join(lab_bun_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    filter(labresultoffset <= kdigo3_offset) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, bun_k1 = bun) %>%
    ungroup()
  dat <- dat %>% left_join(bun_k1, by="patientunitstayid")
  message(paste0("  With bun_k1: ", sum(!is.na(dat$bun_k1))))
  
  # bun_k2
  bun_k2 <- dat_keys %>%
    left_join(lab_bun_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    mutate(hours_after = (labresultoffset - kdigo3_offset) / 60) %>%
    filter(hours_after > 0, hours_after <= 24) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, bun_k2 = bun) %>%
    ungroup()
  dat <- dat %>% left_join(bun_k2, by="patientunitstayid")
  message(paste0("  With bun_k2: ", sum(!is.na(dat$bun_k2))))
  
  # bun_k3
  bun_k3 <- dat_keys %>%
    left_join(lab_bun_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    mutate(hours_after = (labresultoffset - kdigo3_offset) / 60) %>%
    filter(hours_after > 24, hours_after <= 48) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, bun_k3 = bun) %>%
    ungroup()
  dat <- dat %>% left_join(bun_k3, by="patientunitstayid")
  message(paste0("  With bun_k3: ", sum(!is.na(dat$bun_k3))))
}

# Potassium
if(exists("lab_potassium") && nrow(lab_potassium) > 0) {
  message("  Potassium...")
  lab_pot_filtered <- lab_potassium %>% filter(patientunitstayid %in% needed_patients)
  
  # pot_k1
  pot_k1 <- dat_keys %>%
    left_join(lab_pot_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    filter(labresultoffset <= kdigo3_offset) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, pot_k1 = potassium) %>%
    ungroup()
  dat <- dat %>% left_join(pot_k1, by="patientunitstayid")
  message(paste0("  With pot_k1: ", sum(!is.na(dat$pot_k1))))
  
  # pot_k2
  pot_k2 <- dat_keys %>%
    left_join(lab_pot_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    mutate(hours_after = (labresultoffset - kdigo3_offset) / 60) %>%
    filter(hours_after > 0, hours_after <= 24) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, pot_k2 = potassium) %>%
    ungroup()
  dat <- dat %>% left_join(pot_k2, by="patientunitstayid")
  message(paste0("  With pot_k2: ", sum(!is.na(dat$pot_k2))))
  
  # pot_k3
  pot_k3 <- dat_keys %>%
    left_join(lab_pot_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    mutate(hours_after = (labresultoffset - kdigo3_offset) / 60) %>%
    filter(hours_after > 24, hours_after <= 48) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, pot_k3 = potassium) %>%
    ungroup()
  dat <- dat %>% left_join(pot_k3, by="patientunitstayid")
  message(paste0("  With pot_k3: ", sum(!is.na(dat$pot_k3))))
}

# pH
if(exists("lab_ph") && nrow(lab_ph) > 0) {
  message("  pH...")
  lab_ph_filtered <- lab_ph %>% filter(patientunitstayid %in% needed_patients)
  
  # ph_k1
  ph_k1 <- dat_keys %>%
    left_join(lab_ph_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    filter(labresultoffset <= kdigo3_offset) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, ph_k1 = ph) %>%
    ungroup()
  dat <- dat %>% left_join(ph_k1, by="patientunitstayid")
  message(paste0("  With ph_k1: ", sum(!is.na(dat$ph_k1))))
  
  # ph_k2
  ph_k2 <- dat_keys %>%
    left_join(lab_ph_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    mutate(hours_after = (labresultoffset - kdigo3_offset) / 60) %>%
    filter(hours_after > 0, hours_after <= 24) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, ph_k2 = ph) %>%
    ungroup()
  dat <- dat %>% left_join(ph_k2, by="patientunitstayid")
  message(paste0("  With ph_k2: ", sum(!is.na(dat$ph_k2))))
  
  # ph_k3
  ph_k3 <- dat_keys %>%
    left_join(lab_ph_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    mutate(hours_after = (labresultoffset - kdigo3_offset) / 60) %>%
    filter(hours_after > 24, hours_after <= 48) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, ph_k3 = ph) %>%
    ungroup()
  dat <- dat %>% left_join(ph_k3, by="patientunitstayid")
  message(paste0("  With ph_k3: ", sum(!is.na(dat$ph_k3))))
}

# Lactate (k1 and k2)
if(exists("lab_lactate") && nrow(lab_lactate) > 0) {
  message("  Lactate...")
  lab_lactate_filtered <- lab_lactate %>% filter(patientunitstayid %in% needed_patients)
  lactate_k1 <- dat_keys %>%
    left_join(lab_lactate_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    filter(labresultoffset <= kdigo3_offset) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, lactate_k1 = lactate) %>%
    ungroup()
  lactate_k2 <- dat_keys %>%
    left_join(lab_lactate_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    mutate(hours_after = (labresultoffset - kdigo3_offset) / 60) %>%
    filter(hours_after > 0, hours_after <= 24) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, lactate_k2 = lactate) %>%
    ungroup()
  dat <- dat %>% left_join(lactate_k1, by="patientunitstayid") %>% left_join(lactate_k2, by="patientunitstayid")
  message(paste0("  With lactate_k1: ", sum(!is.na(dat$lactate_k1)), ", lactate_k2: ", sum(!is.na(dat$lactate_k2))))
}

# Bicarbonate (k1 and k2)
if(exists("lab_bicarbonate") && nrow(lab_bicarbonate) > 0) {
  message("  Bicarbonate...")
  lab_bicarbonate_filtered <- lab_bicarbonate %>% filter(patientunitstayid %in% needed_patients)
  bicarbonate_k1 <- dat_keys %>%
    left_join(lab_bicarbonate_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    filter(labresultoffset <= kdigo3_offset) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, bicarbonate_k1 = bicarbonate) %>%
    ungroup()
  bicarbonate_k2 <- dat_keys %>%
    left_join(lab_bicarbonate_filtered, by="patientunitstayid", relationship="many-to-many") %>%
    mutate(hours_after = (labresultoffset - kdigo3_offset) / 60) %>%
    filter(hours_after > 0, hours_after <= 24) %>%
    group_by(patientunitstayid) %>%
    arrange(desc(labresultoffset)) %>%
    slice(1) %>%
    select(patientunitstayid, bicarbonate_k2 = bicarbonate) %>%
    ungroup()
  dat <- dat %>% left_join(bicarbonate_k1, by="patientunitstayid") %>% left_join(bicarbonate_k2, by="patientunitstayid")
  message(paste0("  With bicarbonate_k1: ", sum(!is.na(dat$bicarbonate_k1)), ", bicarbonate_k2: ", sum(!is.na(dat$bicarbonate_k2))))
}

# sofa_24hours: APACHE score rescaled to the SOFA range
# APACHE 0-71 -> 0-24 (factor 0.15)
if(exists("apache") && nrow(apache) > 0) {
  message("  APACHE score -> sofa_24hours...")
  apache_scores <- apache %>%
    filter(patientunitstayid %in% needed_patients) %>%
    select(patientunitstayid, apachescore) %>%
    distinct()
  dat <- dat %>% left_join(apache_scores, by="patientunitstayid")
  dat <- dat %>% mutate(sofa_24hours = pmin(24, pmax(0, coalesce(apachescore, 0) * 0.15)))
  message(paste0("  With sofa_24hours: ", sum(!is.na(dat$sofa_24hours))))
}

# ============================================
# 11.5 AKI stage features
# ============================================
message("\nStep 11.5: AKI stage features...")

# aki_stage: creatinine-based stage
dat$aki_stage <- dat$aki_stage_creat

# aki_stage_uo: urine-output stage
# KDIGO urine output criteria:
# Stage 1: <0.5 ml/kg/hr for 6-12h
# Stage 2: <0.5 ml/kg/hr for >12h
# Stage 3: <0.3 ml/kg/hr for >24h OR anuria >12h
# Simplified version (weight 70 kg if missing)
dat <- dat %>%
  mutate(
    weight_est = ifelse(is.na(weight), 70, weight),
    uo_rate_6hr = uo_rt_6hr / weight_est,
    uo_rate_12hr = uo_rt_12hr / weight_est,
    uo_rate_24hr = uo_rt_24hr / weight_est,
    aki_stage_uo = case_when(
      uo_rate_24hr < 0.3 ~ 3,
      uo_rate_12hr < 0.5 ~ 2,
      uo_rate_6hr < 0.5 ~ 1,
      TRUE ~ 0
    )
  ) %>%
  select(-weight_est, -uo_rate_6hr, -uo_rate_12hr, -uo_rate_24hr)

message(paste0("With aki_stage: ", sum(!is.na(dat$aki_stage))))
message(paste0("With aki_stage_uo: ", sum(!is.na(dat$aki_stage_uo))))

# ============================================
# 12. RRT labels a1/a2/a3 and hospital-free days (as in MIMIC-IV)
# ============================================
message("\nStep 12: labels...")

dat <- dat %>%
  mutate(
    a1 = ifelse(!is.na(aki_to_rrt_hours) & aki_to_rrt_hours >= 0 & aki_to_rrt_hours < 24, 1, 0),
    a2 = ifelse(!is.na(aki_to_rrt_hours) & aki_to_rrt_hours >= 0 & aki_to_rrt_hours < 48, 1, 0),
    a3 = ifelse(!is.na(aki_to_rrt_hours) & aki_to_rrt_hours >= 0 & aki_to_rrt_hours < 72, 1, 0)
  ) %>%
  mutate(
    a1 = ifelse(is.na(a1), 0, a1),
    a2 = ifelse(is.na(a2), 0, a2),
    a3 = ifelse(is.na(a3), 0, a3)
  )

# hfd: days alive and out of hospital within 60 days (not used by the model)
# unitdischargeoffset and kdigo3_offset are in minutes
dat <- dat %>%
  mutate(
    los_from_aki_days = (unitdischargeoffset - kdigo3_offset) / (60 * 24),
    hospital_expire_flag = as.integer(grepl("Expired|Death", hospitaldischargestatus, ignore.case = TRUE)),
    hfd = ifelse(hospital_expire_flag == 1, 0, pmax(0, pmin(60, 60 - los_from_aki_days)))
  )

# immunosuppressant: not available, set to 0
if(!"immunosuppressant" %in% colnames(dat)) dat$immunosuppressant <- 0

message(paste0("  a1=1: ", sum(dat$a1), ", a2=1: ", sum(dat$a2), ", a3=1: ", sum(dat$a3)))
message(paste0("  Median hfd: ", round(median(dat$hfd, na.rm=TRUE), 1), " days"))

# Exclude deaths within 3 days of T0 (as in MIMIC-IV)
dat <- dat %>% mutate(aki_to_death_days = ifelse(hospital_expire_flag == 1, los_from_aki_days, NA))
td_surv <- dat$aki_to_death_days > 3 | is.na(dat$aki_to_death_days)
dat <- dat[td_surv, ]
message(paste0("  After excluding deaths within 3 days: ", nrow(dat)))

# 13. Save
output_dir <- "../../data/"
if(!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)

saveRDS(dat, paste0(output_dir, "eicu_preprocessed.rds"))
write.csv(dat, paste0(output_dir, "eicu_preprocessed.csv"), row.names = FALSE)

message(paste0("\nSaved to: ", output_dir))
message(paste0("- eicu_preprocessed.rds"))
message(paste0("- eicu_preprocessed.csv"))
message(paste0("\nData: ", nrow(dat), " rows x ", ncol(dat), " columns"))
