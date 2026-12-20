# ============================================
# MIMIC-IV preprocessing (units aligned with eICU-CRD)
# T0 = first KDIGO stage 3 time; k2 = 0-24 h after T0; outcome a1 = RRT within 24 h of T0
# Snapshots k1/k2/k3; RRT labels a1/a2/a3 (0-24, 0-48, 0-72 h)
# ============================================

library(dplyr)

# 1. Load tables
source("load_from_database.R")

message("\n=== Preprocessing ===")

# ============================================
# Step 1: eligibility
# ============================================
message("\nStep 1: eligibility...")

# Age >= 18 years
age_eligible_icustays <- icustay_detail %>% 
  filter(admission_age>=18) %>% 
  select(icustay_id, hadm_id, subject_id)
message(paste0("  Age >= 18: ", nrow(age_eligible_icustays)))

# ESRD codes
ckd_ineligible_subject <- esrd_patients %>% rename(subject_id = subject_id, hadm_id = hadm_id)
message(paste0("  ESRD patients: ", nrow(ckd_ineligible_subject)))

# KDIGO stage 3
kdigo_eligible_icustays <- kdigo_stages %>% filter(aki_stage==3) %>% 
  mutate(charttime=as.POSIXct(charttime, format="%Y-%m-%d %H:%M:%OS")) %>%
  group_by(icustay_id) %>% arrange(charttime) %>%
  filter(row_number()==1) %>% rename(charttime.kdigo3 = charttime)
message(paste0("  KDIGO stage 3: ", nrow(kdigo_eligible_icustays)))

# Combine criteria
eligible_icustays_temp <- age_eligible_icustays %>% 
  filter(!subject_id %in% ckd_ineligible_subject$subject_id, 
         icustay_id %in% kdigo_eligible_icustays$icustay_id)
eligible_icustays1 <- merge(x=eligible_icustays_temp, y=kdigo_eligible_icustays, by="icustay_id", all.x=TRUE)
message(paste0("  Age + no ESRD + stage 3: ", nrow(eligible_icustays1)))

# Any ventilation record in the ICU stay (any time; includes supplemental oxygen)
vm_eligible_icustay <- merge(eligible_icustays1, ventilation_durations, by="icustay_id", all.x = TRUE) %>%
  mutate(starttime=as.POSIXct(starttime, format="%Y-%m-%d %H:%M:%OS"),
         endtime=as.POSIXct(endtime, format="%Y-%m-%d %H:%M:%OS")) %>%
  mutate(vm_to_aki_hours=difftime(starttime, charttime.kdigo3, unit="hours")) %>%
  filter(!is.na(vm_to_aki_hours))

# Any vasoactive agent in the ICU stay (any time)
vaso_eligible_icustay <- merge(eligible_icustays1, vasopressor_durations, by="icustay_id", all.x = TRUE) %>%
  mutate(starttime=as.POSIXct(starttime, format="%Y-%m-%d %H:%M:%OS"),
         endtime=as.POSIXct(endtime, format="%Y-%m-%d %H:%M:%OS")) %>%
  mutate(vaso_to_aki_hours=difftime(starttime, charttime.kdigo3, unit="hours")) %>%
  filter(!is.na(vaso_to_aki_hours))

eligible_icustays2 <- eligible_icustays1 %>% 
  filter(icustay_id %in% vm_eligible_icustay$icustay_id | icustay_id %in% vaso_eligible_icustay$icustay_id)
message(paste0("  + ventilation or vasoactive agent: ", nrow(eligible_icustays2)))

# Remove duplicates
eligible_icustays3 <- merge(x=eligible_icustays2, y=icustay_detail, by="icustay_id", all.x = TRUE, suffixes = c("", ".y")) %>%
  group_by(subject_id) %>% arrange(subject_id, icu_intime) %>% filter(row_number()==1) %>%
  select(-ends_with(".y"))
message(paste0("  After de-duplication: ", nrow(eligible_icustays3)))

# Exclude patients with RRT before T0
rrt_before_aki <- merge(eligible_icustays3, pivoted_rrt, by = "icustay_id", all = TRUE) %>% 
  mutate(charttime=as.POSIXct(charttime, format="%Y-%m-%d %H:%M:%OS")) %>%
  rename(charttime.rrt = charttime) %>%
  filter(charttime.rrt<charttime.kdigo3, dialysis_active==1) %>%
  group_by(subject_id) %>% arrange(subject_id, charttime.rrt) %>% filter(row_number()==1)

eligible_icustays4 <- filter(eligible_icustays3, !(icustay_id %in% rrt_before_aki$icustay_id))
message(paste0("  Without RRT before T0: ", nrow(eligible_icustays4)))

# ============================================
# Step 2: RRT times
# ============================================
message("\nStep 2: RRT times...")

firstrrt <- pivoted_rrt %>% rename(charttime.rrt=charttime) %>%
  filter(dialysis_active==1) %>% group_by(icustay_id) %>% arrange(icustay_id, charttime.rrt) %>%
  filter(row_number()==1)

dat <- merge(x=eligible_icustays4, y=firstrrt, by="icustay_id", all.x = TRUE) %>%
  mutate(dod=as.POSIXct(dod, format="%Y-%m-%d %H:%M:%OS"),
         aki_to_rrt_hours=as.numeric(difftime(charttime.rrt, charttime.kdigo3, unit="hours")),
         aki_to_death_days=as.numeric(difftime(dod, charttime.kdigo3, unit="days"))) 

message(paste0("  With an RRT record: ", sum(!is.na(dat$aki_to_rrt_hours))))

# Weight and SOFA
message("  Adding weight and SOFA...")

# Weight: last record before T0
baseline_weight <- dat %>%
  left_join(weight_durations %>% select(icustay_id, starttime, weight), by="icustay_id") %>%
  mutate(
    weight_starttime = as.POSIXct(starttime, format="%Y-%m-%d %H:%M:%OS"),
    weight_to_aki = as.numeric(difftime(weight_starttime, charttime.kdigo3, units="hours"))
  ) %>%
  filter(weight_to_aki <= 0) %>%
  group_by(icustay_id) %>%
  arrange(desc(weight_to_aki)) %>%
  filter(row_number() == 1) %>%
  select(icustay_id, weight) %>%
  ungroup()

dat <- dat %>% left_join(baseline_weight, by="icustay_id")

# SOFA: first ICU day (first_day_sofa)
if(exists("pivoted_sofa") && "sofa_24hours" %in% colnames(pivoted_sofa)) {
  sofa_data <- pivoted_sofa %>% select(icustay_id, sofa_24hours)
} else if(exists("pivoted_sofa") && "sofa" %in% colnames(pivoted_sofa)) {
  sofa_data <- pivoted_sofa %>% select(icustay_id, sofa) %>% rename(sofa_24hours = sofa)
} else {
  sofa_data <- first_day_sofa %>% select(icustay_id, sofa_24hours = sofa)
}
dat <- dat %>% left_join(sofa_data, by="icustay_id")

message(paste0("  With weight: ", sum(!is.na(dat$weight))))
message(paste0("  With SOFA: ", sum(!is.na(dat$sofa_24hours))))

# k1 BUN, potassium and pH: mean of first-ICU-day min and max
message("  Adding laboratory values...")

# BUN and potassium from first_day_lab
lab_features <- first_day_lab %>%
  select(icustay_id, bun_min, bun_max, potassium_min, potassium_max) %>%
  mutate(
    bun_k1 = (bun_min + bun_max) / 2,
    pot_k1 = (potassium_min + potassium_max) / 2
  ) %>%
  select(icustay_id, bun_k1, pot_k1)

dat <- dat %>% left_join(lab_features, by="icustay_id")

# pH from first_day_bg
if(exists("first_day_bg") && "ph_min" %in% colnames(first_day_bg)) {
  bg_features <- first_day_bg %>%
    select(icustay_id, ph_min, ph_max) %>%
    mutate(ph_k1 = (ph_min + ph_max) / 2) %>%
    select(icustay_id, ph_k1)
  dat <- dat %>% left_join(bg_features, by="icustay_id")
}

message(paste0("  With BUN: ", sum(!is.na(dat$bun_k1))))
message(paste0("  With potassium: ", sum(!is.na(dat$pot_k1))))
if("ph_k1" %in% colnames(dat)) {
  message(paste0("  With pH: ", sum(!is.na(dat$ph_k1))))
}

# ============================================
# Step 3: snapshots k1/k2/k3
# ============================================
message("\nStep 3: snapshots...")

# icustay_id of included patients
needed_icustays <- unique(dat$icustay_id)

# KDIGO records of included patients
kdigo_filtered <- kdigo_stages %>%
  filter(icustay_id %in% needed_icustays) %>%
  select(icustay_id, charttime, creat, uo_rt_24hr) %>%
  rename(charttime_lab = charttime, creat_val = creat, uo_val = uo_rt_24hr)

# Key columns of dat for joins
dat_keys <- dat %>% select(icustay_id, charttime.kdigo3) %>% distinct()

# k1: last value at or before T0
lab_k1 <- dat_keys %>%
  left_join(kdigo_filtered, by="icustay_id", relationship="many-to-many") %>%
  mutate(charttime_lab = as.POSIXct(charttime_lab, format="%Y-%m-%d %H:%M:%OS"),
         lab_to_aki = as.numeric(difftime(charttime_lab, charttime.kdigo3, units="hours"))) %>%
  filter(lab_to_aki <= 0, !is.na(creat_val)) %>%
  group_by(icustay_id) %>%
  arrange(desc(lab_to_aki)) %>%
  filter(row_number() == 1) %>%
  select(icustay_id, creat_k1 = creat_val, uo_k1 = uo_val) %>%
  ungroup()

dat <- dat %>% left_join(lab_k1, by="icustay_id")

# k2: last value 0-24 h after T0
lab_k2 <- dat_keys %>%
  left_join(kdigo_filtered, by="icustay_id", relationship="many-to-many") %>%
  mutate(charttime_lab = as.POSIXct(charttime_lab, format="%Y-%m-%d %H:%M:%OS"),
         lab_to_aki = as.numeric(difftime(charttime_lab, charttime.kdigo3, units="hours"))) %>%
  filter(lab_to_aki > 0, lab_to_aki <= 24, !is.na(creat_val)) %>%
  group_by(icustay_id) %>%
  arrange(desc(lab_to_aki)) %>%
  filter(row_number() == 1) %>%
  select(icustay_id, creat_k2 = creat_val, uo_k2 = uo_val) %>%
  ungroup()

dat <- dat %>% left_join(lab_k2, by="icustay_id")

# k2 bun, potassium and ph from the labevents time series (last value 0-24 h after T0)
if(exists("pivoted_lab_timeseries") && nrow(pivoted_lab_timeseries) > 0 && "hadm_id" %in% colnames(dat)) {
  pivoted_lab_timeseries$charttime <- as.POSIXct(pivoted_lab_timeseries$charttime, format="%Y-%m-%d %H:%M:%OS")
  dat_keys_hadm <- dat %>% select(hadm_id, icustay_id, charttime.kdigo3) %>% distinct()
  
  for (lab_name in c("bun", "potassium", "ph", "lactate", "bicarbonate")) {
    col_k2 <- paste0(if(lab_name=="potassium") "pot" else lab_name, "_k2")
    lab_col <- lab_name
    if (!lab_col %in% colnames(pivoted_lab_timeseries)) next
    tmp <- dat_keys_hadm %>%
      left_join(pivoted_lab_timeseries %>% select(hadm_id, charttime, !!sym(lab_col)), by="hadm_id") %>%
      mutate(charttime = as.POSIXct(charttime, format="%Y-%m-%d %H:%M:%OS"),
             lab_to_aki = as.numeric(difftime(charttime, charttime.kdigo3, units="hours"))) %>%
      filter(lab_to_aki > 0, lab_to_aki <= 24, !is.na(!!sym(lab_col))) %>%
      group_by(icustay_id) %>%
      arrange(desc(lab_to_aki)) %>%
      filter(row_number() == 1) %>%
      ungroup() %>%
      select(icustay_id, !!sym(col_k2) := !!sym(lab_col))
    dat <- dat %>% left_join(tmp, by="icustay_id")
  }
  message(paste0("  With bun_k2: ", sum(!is.na(dat$bun_k2))))
  message(paste0("  With pot_k2: ", sum(!is.na(dat$pot_k2))))
  message(paste0("  With ph_k2: ", sum(!is.na(dat$ph_k2))))
  if("lactate_k2" %in% colnames(dat)) message(paste0("  With lactate_k2: ", sum(!is.na(dat$lactate_k2))))
  if("bicarbonate_k2" %in% colnames(dat)) message(paste0("  With bicarbonate_k2: ", sum(!is.na(dat$bicarbonate_k2))))
  # k1 lactate and bicarbonate: last value before T0
  for (lab_name in c("lactate", "bicarbonate")) {
    if (!lab_name %in% colnames(pivoted_lab_timeseries)) next
    col_k1 <- paste0(lab_name, "_k1")
    tmp <- dat_keys_hadm %>%
      left_join(pivoted_lab_timeseries %>% select(hadm_id, charttime, !!sym(lab_name)), by="hadm_id") %>%
      mutate(charttime = as.POSIXct(charttime, format="%Y-%m-%d %H:%M:%OS"),
             lab_to_aki = as.numeric(difftime(charttime, charttime.kdigo3, units="hours"))) %>%
      filter(lab_to_aki <= 0, !is.na(!!sym(lab_name))) %>%
      group_by(icustay_id) %>%
      arrange(desc(lab_to_aki)) %>%
      filter(row_number() == 1) %>%
      ungroup() %>%
      select(icustay_id, !!sym(col_k1) := !!sym(lab_name))
    dat <- dat %>% left_join(tmp, by="icustay_id")
  }
  if("lactate_k1" %in% colnames(dat)) message(paste0("  With lactate_k1: ", sum(!is.na(dat$lactate_k1))))
  if("bicarbonate_k1" %in% colnames(dat)) message(paste0("  With bicarbonate_k1: ", sum(!is.na(dat$bicarbonate_k1))))
}

# k3: last value 24-48 h after T0 (extracted, not used by the model)
lab_k3 <- dat_keys %>%
  left_join(kdigo_filtered, by="icustay_id", relationship="many-to-many") %>%
  mutate(charttime_lab = as.POSIXct(charttime_lab, format="%Y-%m-%d %H:%M:%OS"),
         lab_to_aki = as.numeric(difftime(charttime_lab, charttime.kdigo3, units="hours"))) %>%
  filter(lab_to_aki > 24, lab_to_aki <= 48, !is.na(creat_val)) %>%
  group_by(icustay_id) %>%
  arrange(desc(lab_to_aki)) %>%
  filter(row_number() == 1) %>%
  select(icustay_id, creat_k3 = creat_val, uo_k3 = uo_val) %>%
  ungroup()

dat <- dat %>% left_join(lab_k3, by="icustay_id")

message(paste0("  With creat_k1: ", sum(!is.na(dat$creat_k1))))
message(paste0("  With creat_k2: ", sum(!is.na(dat$creat_k2))))
message(paste0("  With creat_k3: ", sum(!is.na(dat$creat_k3))))

# ============================================
# Step 4: RRT labels a1/a2/a3
# ============================================
message("\nStep 4: RRT labels...")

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

message(paste0("  a1=1 (RRT 0-24 h): ", sum(dat$a1)))
message(paste0("  a2=1 (RRT 0-48 h): ", sum(dat$a2)))
message(paste0("  a3=1 (RRT 0-72 h): ", sum(dat$a3)))

# ============================================
# Step 5: hospital-free days (hfd, not used by the model)
# ============================================
message("\nStep 5: hospital-free days...")

# hfd = days alive and out of hospital within 60 days
dat <- dat %>%
  mutate(
    admittime = as.POSIXct(admittime, format="%Y-%m-%d %H:%M:%OS"),
    dischtime = as.POSIXct(dischtime, format="%Y-%m-%d %H:%M:%OS"),
    horizon = charttime.kdigo3 + 60 * 24 * 3600,  # 60 days
    # Days in hospital after T0
    los_from_aki = as.numeric(difftime(dischtime, charttime.kdigo3, units="days")),
    # hfd = 60 - days in hospital; 0 for in-hospital deaths
    hfd = ifelse(hospital_expire_flag == 1, 0,
                 pmax(0, pmin(60, 60 - los_from_aki)))
  )

message(paste0("  With hfd: ", sum(!is.na(dat$hfd))))
message(paste0("  Median hfd: ", round(median(dat$hfd, na.rm=TRUE), 1), " days"))

# ============================================
# Step 6: exclude early deaths and save
# ============================================
message("\nStep 6: excluding early deaths...")

# Exclude deaths within 3 days of T0
td_surv <- dat$aki_to_death_days > 3 | is.na(dat$aki_to_death_days)
dat <- dat[td_surv, ]
message(paste0("  After excluding deaths within 3 days: ", nrow(dat)))

# ============================================
# Save
# ============================================
message("\n=== Saving ===")

output_dir <- "../../data/"
if(!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)

saveRDS(dat, paste0(output_dir, "mimic_preprocessed.rds"))
write.csv(dat, paste0(output_dir, "mimic_preprocessed.csv"), row.names = FALSE)

message(paste0("Included patients: ", nrow(dat)))
message(paste0("Any RRT within 72 h: ", sum(dat$a1 | dat$a2 | dat$a3), " (", round(sum(dat$a1 | dat$a2 | dat$a3)/nrow(dat)*100, 1), "%)"))
message(paste0("Data: ", nrow(dat), " rows x ", ncol(dat), " columns"))
message(paste0("\nSaved to: ", output_dir))
