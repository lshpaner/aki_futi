################################################################################
############################# Path Variables ###################################
################################################################################

import os

model_output = "model_output"  # model output path

################################################################################
############################# Mlflow Variables #################################
################################################################################

mlflow_artifacts_data = "./mlruns/preprocessing"
mlflow_models_data = "./mlruns/models"
mlflow_models_copy = "./mlruns/models_copy"

artifact_data = "artifacts/"  # path to store mlflow artifacts
profile_data = "profile_data"  # path to store pandas profiles in
data_path = "data/processed/"


# One Hot Encoded Vars to Be Omitted
cat_vars = []


################################################################################
########################## Variable/DataFrame Constants ########################
################################################################################

var_index = "patient_id"  # id index (added in data_gen.py; the raw file has none)
age = "age_years"  # age
age_bin = ""  # bin of ages for stratification only
main_df = "df.parquet"  # main dataframe file name

miss_col_thresh = 40  # max % missing tolerated per column (drops PCT at 54%, P at 43%)
perc_below_indiv = f"perc_below_{miss_col_thresh}_indiv"
miss_row_thresh = 0.5  # missingness threshold (rows) tolerated based on dev. set
percent_miss = "percentage_missing"  # new col for percentage missing in rows
miss_indicator = "missing_indicator"  # indicator for percentage missing (0,1)


################################################################################
######################### AKI-fUTI Column Definitions ##########################
################################################################################
# The raw Mendeley sheet (Foglio1) has Italian-style headers with spaces and
# trailing whitespace. preprocessing.py strips them and renames to snake_case.

rename_map = {
    "age years": "age_years",
    "Q crea": "q_crea",
    "ebSCr": "ebscr",
    "mbSCr": "mbscr",
    "AKI mbSCr": "aki_mbscr",
    "AKI ebSCr": "aki_ebscr",
    "days of hospitalization": "days_hospitalization",
    "PN<2,5kg": "low_birth_weight",
    "Preterm birth": "preterm_birth",
    "Gender M1 F0": "male",
    "Preexisting CAKUT S1/N0": "preexisting_cakut",
    "CKD 0 1": "ckd",
    "CKD stage": "ckd_stage",
    "Known mbSCr": "known_mbscr",
    "basal creatinine merged mbsct+ebscr": "basal_creatinine",
    "Recurrent UTIs": "recurrent_utis",
    "Number of previous UTIs": "n_previous_utis",
    "firs UTI episode": "first_uti_episode",
    "GCS<15": "gcs_lt_15",
    "Vomiting": "vomiting",
    "Max body temperature": "max_temp",
    "dehydration": "dehydration",
    "Refill >2sec": "cap_refill_gt_2s",
    "Sepsis": "sepsis",
    "Weight": "weight_kg",
    "Bolus of NaCl 0.9%": "nacl_bolus",
    "Intravenous rehydration": "iv_rehydration",
    "HR>2SDS": "hr_gt_2sds",
    "max SCr during hospitalization": "max_scr",
    "AKI": "aki",
    "AKI stages": "aki_stage",
    "Na": "na",
    "K": "k",
    "Cl": "cl",
    "P": "phosphate",
    "Ca": "calcium",
    "CRP": "crp",
    "PCT": "pct",
    "BUN": "bun",
    "WBC": "wbc",
    "N": "neutrophils",
    "Ht": "hematocrit",
    "Hb": "hemoglobin",
    "PLT": "platelets",
    "Nephrotoxic drugs": "nephrotoxic_drugs",
    "non-coli infection": "non_coli_infection",
    "hyperecoic cortex": "hyperechoic_cortex",
    "IDN>2SFU": "hydronephrosis_gt_sfu2",
    "urothelial thickness": "urothelial_thickening",
    "megaureter": "megaureter",
    "VUR": "vur",
    "dilated VUR": "dilated_vur",
    "PUV": "puv",
    "UPJO": "upjo",
    "hypodysplasia": "hypodysplasia",
    "Vesical abnormalities": "bladder_abnormalities",
    "CAKUT 1 0": "cakut_any",
    "Bilateral CAKUT": "bilateral_cakut",
    "VCUG 0 1": "vcug_done",
}

# Columns stored as text because some cells use a decimal comma ("4,7")
decimal_comma_cols = [
    "weight_kg",
    "k",
    "phosphate",
    "calcium",
    "hematocrit",
    "hemoglobin",
]

# Leakage: the AKI definition itself, or measured after admission
leakage_cols = [
    # creatinine and the AKI calculation (AKI = KDIGO on max SCr vs baseline)
    "max_scr",
    "aki_mbscr",
    "aki_ebscr",
    "aki_stage",
    "q_crea",
    "ebscr",
    "mbscr",
    "known_mbscr",
    "basal_creatinine",
    # consequence of the episode
    "days_hospitalization",
    # VCUG is done weeks after the infection
    "vur",
    "dilated_vur",
    "vcug_done",
    # CAKUT diagnoses that include the post-admission workup
    # (preexisting_cakut is the admission-time version and is kept)
    "cakut_any",
    "bilateral_cakut",
    "puv",
    "upjo",
    "hypodysplasia",
    "megaureter",
    "bladder_abnormalities",
]

# Timing unclear relative to the AKI. Excluded from the core model; flip
# `include_uncertain_cols` in core/config.py for a sensitivity analysis.
uncertain_timing_cols = [
    "hyperechoic_cortex",
    "hydronephrosis_gt_sfu2",
    "urothelial_thickening",
    "non_coli_infection",  # culture result arrives at 24-48 h
    "bun",  # drawn with creatinine, partly restates the outcome
    "nephrotoxic_drugs",
    "nacl_bolus",
    "iv_rehydration",
    "ckd",
    "ckd_stage",
]

# Redundant with a kept column, or too sparse
redundant_cols = [
    "first_uti_episode",  # == (n_previous_utis == 0)
    "recurrent_utis",  # derived from n_previous_utis
    "pct",  # 54% missing
    "phosphate",  # 43% missing
    "calcium",  # 26% missing
    "hematocrit",  # ~ hemoglobin
    "wbc",  # ~ neutrophils
]

# False: core admission-time model. True: sensitivity analysis that keeps the
# uncertain_timing_cols above.
include_uncertain_cols = False

# Admission-time features for the core model
core_features = [
    # background
    "age_years",
    "male",
    "preterm_birth",
    "low_birth_weight",
    "weight_kg",
    "preexisting_cakut",
    "n_previous_utis",
    # presentation
    "max_temp",
    "vomiting",
    "gcs_lt_15",
    "dehydration",
    "cap_refill_gt_2s",
    "hr_gt_2sds",
    "sepsis",
    # admission labs
    "na",
    "k",
    "cl",
    "crp",
    "neutrophils",
    "hemoglobin",
    "platelets",
]

# Missingness indicators are added only for these (>10% missing); adding one
# per column would double the feature count on 124 events.
missing_indicator_cols = ["low_birth_weight", "neutrophils"]

## DataBricks
databricks_username = "/" + "/".join(os.getcwd().split("/")[2:-1]) + "/"


################################################################################

# The below artificat name is used for preprocessing alone
exp_artifact_name = "preprocessing"
preproc_run_name = "preprocessing"
artifact_run_id = "preprocessing"
artifact_name = "preprocessing"


################################################################################
############################## SHAP Constants ##################################

shap_artifact_name = "explainer"
shap_run_name = "explainer"
shap_artifacts_data = "./mlruns/explainer"


################################################################################
############################### Target Outcome #################################

target_outcome = "aki"
