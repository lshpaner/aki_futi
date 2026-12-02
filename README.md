<table border="0" cellspacing="0" cellpadding="0">
  <tr>
    <td valign="middle">
      <h1>Predicting Acute Kidney Injury in Children with Febrile Urinary Tract Infection</h1>
      <p>About one in seven children hospitalized for a febrile UTI develops acute kidney injury, yet the published risk factors depend on congenital anomalies of the kidney and urinary tract (CAKUT) often diagnosed only during the workup that follows admission. This project builds machine learning models on the open AKI-fUTI cohort (849 children, Italian multicenter) using only information available at admission, validates them with stratified cross-validation, and compares them against the published logistic model on discrimination, precision-recall and calibration.</p>
    </td>
    <td valign="middle" width="340" align="center">
      <img src="assets/aki_futi_logo.svg" alt="AKI-fUTI" width="340"/>
    </td>
  </tr>
</table>

AKI-fUTI: Predicting Acute Kidney Injury in Children with Febrile UTI
=====================================================================

Machine learning models that predict acute kidney injury (AKI, KDIGO serum
creatinine criteria) in children hospitalized for a febrile urinary tract
infection, using only information available at admission. Built on the
`cookie_model` template (`model-tuner`, `eda-toolkit`, `equiboots`).

---

## Dataset Summary

- **Dataset**: AKI-fUTI, Marzuillo P. (2023), Mendeley Data, V1,
  DOI [10.17632/9h8vxc5cyy.1](https://data.mendeley.com/datasets/9h8vxc5cyy/1) (CC BY 4.0)
- **Source study**: Marzuillo P, et al. Acute kidney injury in children
  hospitalised for febrile urinary tract infection. *Acta Paediatrica*
  2024;113(7):1711-1719. doi:10.1111/apa.17247
- **Cohort**: 849 children (median age 0.5 years), Italian multicenter
  (CAKUT-UTI SINePe study group)
- **Outcome**: `aki` (124 events, 14.6%)
- **Features**: 21 admission-time features plus 2 missingness flags, cut down
  from 59 raw columns. See `references/feature_decisions.md`.
- **Validation**: stratified 10-fold cross-validation (no train/val/test
  split; too few events)

### Getting the data

Mendeley has no direct-download URL. Download the .xlsx from the dataset page,
then:

```bash
make create_folders
make data_gen RAW_XLSX=/mnt/c/Users/<you>/Downloads/Data_sharing_AKI_UTI.xlsx
make preproc_pipeline
make train_eval_pipeline
```

`data/` is git-ignored; the raw file is never committed.

---

## Key Features

### Initial Setup

- Predefined directory structure for easy replication
- Standardized preprocessing steps:
  - Remove zero-variance features
  - Handle missing values
  - Create missingness indicators
  - Feature engineering

### Modeling (via `model-tuner`)

- Supports `logistic regression`, `random forest`, `xgboost`, `catboost`
- Built-in:
  - Custom hyperparameter tuning (grid/random search)
  - Train/test/val split or k-fold
  - Early stopping
  - Model calibration
  - MLflow logging

### Evaluation

- All metrics automatically logged to **MLflow**
- Easy threshold selection based on precision-recall targets
- SHAP value analysis for model explainability

### Fairness Analysis (via `equiboots`)

- Disparity analysis across sensitive features (e.g., race, sex)
- Bootstrapped comparisons and pointwise metrics
- Visualizations: Violin plots, ROC disparities, etc.

---

## Installation

Supported Python versions: **3.11 and 3.12**. (The pinned CatBoost/XGBoost
stack does not build on 3.13 yet.)

Requires conda (Miniconda or Anaconda) on your PATH. Works on Linux, macOS
and WSL.

```bash
make init_config        # set project name, Python version, env names, outcome(s)
make setup_dir_venv     # folders + conda env + venv + all requirements
make test               # run the unit tests
```

`setup_dir_venv` creates the conda env `CONDA_ENV_NAME` at `PYTHON_VERSION`
(if it doesn't exist), builds `VENV_DIR` from that env's Python, and installs
`requirements.txt` and `requirements-dev.txt` into the venv. Conda only
supplies the Python version; packages live in the venv. Every Make target then
uses the venv's Python directly, so nothing needs to be activated. To work in
a shell, run `source <VENV_DIR>/bin/activate`.

`make fresh_venv` deletes the venv and rebuilds it from scratch (the conda env
is reused). If `make` can't find conda, run it as
`make setup_dir_venv CONDA=/path/to/conda`.

`setup.py` already makes `core`, `preprocessing` and `modeling` importable, so
scripts can be run from the repository root with `python modeling/train.py ...`
or through the Make targets.

## Quick Start

```bash
make preproc_train_eval          # preprocess, train and evaluate every model
make model_explaining_training   # SHAP explainer + per-row explanations
make preproc_pipeline_inf predict
make help                        # list documented targets
make mlflow_ui                   # browse runs at http://localhost:5501
```

## Configuring a New Project

1. `make init_config` updates the Makefile GLOBALS and `target_outcome` in
   `core/constants.py`.
2. Edit the **Training Settings** block in `core/config.py`. These replace
   values that used to be hard-coded in `modeling/train.py`:

   | Setting | What it controls |
   |---|---|
   | `stratify_cols` | Extra columns to stratify the split on (`[]` for y only) |
   | `use_kfold` | K-fold CV instead of train/valid/test. Set `SELECT_METRIC = K-Fold Average Precision` in the Makefile to match |
   | `calibrate` | Probability calibration after training |
   | `optimize_threshold` | Tune the threshold for `target_precision` during evaluation |
   | `ablation_features` | Features dropped for `*_ablation` pipelines |

3. Update `categorical_cols`, the pipelines and the model grids in
   `core/config.py`, and the preprocessing in `preprocessing/`.

Labels are saved per outcome as `data/processed/y_<outcome>.parquet`, so
`OUTCOMES` in the Makefile can list several targets.

## Feature Ablation (fairness checks)

`make ablation` retrains `ABLATION_MODELS` on `ABLATION_PIPELINES` (default
`cat` on `orig_ablation`) without the columns in `ablation_features`. Any
pipeline name with an `_ablation` suffix reuses the base pipeline. Ablation
runs are logged to the `<outcome>_ablation_model` MLflow experiment, so they
never compete with the main models when the best model is picked for
explanations or predictions.

## Re-training

Each training run starts a new MLflow run under the same name. Evaluation,
explanations and prediction always use the newest run per name, so re-running
`make train_*` after the data or grid changes is safe.

## Reporting Helpers

`core/functions.py` includes `evaluate_kfold_oof`, `bootstrap_metric_ci` and
`build_multimodel_performance_table` for point estimates with 95% bootstrap
confidence intervals. `core/model_registry.py` loads any trained model from
`mlruns/` by name (`available()`, `rank()`, `load()`, `load_all()`) without
hard-coded run ids.

## Notebooks

`make requirements_dev` installs an nbstripout filter and a pre-commit hook so
notebook outputs are not committed. CI (`.github/workflows/`) runs the unit
tests and checks that notebooks carry no outputs.

Project Organization
-------------------------

    ├── LICENSE
    ├── Makefile           <- `make help` lists the documented targets
    ├── README.md
    ├── core
    │   ├── config.py      <- paths, training settings, pipelines, model grids
    │   ├── constants.py   <- MLflow paths, column names, target_outcome
    │   ├── functions.py   <- shared helpers (MLflow I/O, metrics, plots, SHAP)
    │   └── model_registry.py <- load trained models from mlruns/ by name
    ├── preprocessing      <- data_gen.py, preprocessing.py, feat_gen.py
    ├── modeling           <- train, evaluation, explainer, explanations, predict
    ├── scripts
    │   └── init_config.py <- used by `make init_config`
    ├── unittests          <- pytest suite (`make test`)
    ├── data               <- external / interim / processed / raw (git-ignored)
    ├── models             <- training and evaluation logs (git-ignored)
    ├── mlruns             <- MLflow tracking store (git-ignored)
    ├── docs               <- Sphinx project
    ├── notebooks          <- Jupyter notebooks. Naming convention is a number
    │                         (for ordering), the creator's initials, and a short
    │                         `-` delimited description, e.g.
    │                         `1.0-jqp-initial-data-exploration`.
    ├── references         <- Data dictionaries, manuals, and other materials
    ├── reports
    │   └── figures
    ├── requirements.txt   <- runtime dependencies
    ├── requirements-dev.txt <- tests, formatting, notebook hooks
    └── setup.py           <- makes core/preprocessing/modeling importable


--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
