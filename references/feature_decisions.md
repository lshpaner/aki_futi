# Feature decisions (59 raw columns to 21 features)

Lists live in `core/constants.py`. Target: `aki` (124/849).

## Kept: admission-time core features (21)

| Group | Features |
|---|---|
| Background | age_years, male, preterm_birth, low_birth_weight, weight_kg, preexisting_cakut, n_previous_utis |
| Presentation | max_temp, vomiting, gcs_lt_15, dehydration, cap_refill_gt_2s, hr_gt_2sds, sepsis |
| Admission labs | na, k, cl, crp, neutrophils, hemoglobin, platelets |

Missingness flags are added for low_birth_weight and neutrophils (about 16% missing each).

## Dropped for leakage (`leakage_cols`)

- AKI definition: max_scr, aki_mbscr, aki_ebscr, aki_stage, q_crea, ebscr, mbscr, known_mbscr, basal_creatinine. Only 204 children have a measured baseline creatinine; the other 645 baselines are estimated from age.
- Outcome of the episode: days_hospitalization.
- VCUG (done weeks later): vur, dilated_vur, vcug_done.
- CAKUT diagnosed during or after the workup: cakut_any (285 children, of whom 165 were not known before admission), bilateral_cakut, puv, upjo, hypodysplasia, megaureter, bladder_abnormalities. preexisting_cakut (120) is the admission-time version and is kept.

## Uncertain timing (`uncertain_timing_cols`, off by default)

Ultrasound findings, non_coli_infection (culture at 24-48 h), bun (drawn with creatinine), nephrotoxic_drugs, nacl_bolus, iv_rehydration, ckd, ckd_stage. Set `include_uncertain_cols = True` in `core/constants.py` for a sensitivity analysis.

## Redundant or sparse (`redundant_cols`)

first_uti_episode and recurrent_utis (duplicate n_previous_utis), pct (54% missing), phosphate (43%), calcium (26%), hematocrit (tracks hemoglobin), wbc (tracks neutrophils).

## Data-quality flags to check

Some lab values look like entry errors: Cl as low as 5.2, K as low as 1.4, hemoglobin up to 29.5 (possibly hematocrit typed in the Hb column). Decimal commas ("4,7") are converted in `preprocessing.py`.
