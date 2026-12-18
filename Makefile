# Makefile
# ------------------------------------------------------------------------------
# GLOBALS
# ------------------------------------------------------------------------------
PROJECT_NAME = aki_futi
PYTHON_VERSION = 3.12
PYTHON_INTERPRETER = python
VENV_DIR = aki_futi_venv
CONDA_ENV_NAME = conda_312

# The venv is built from the conda env's Python (conda supplies the exact
# Python version, the venv holds the packages). Once the venv exists, every
# target runs with the venv's Python, so no activation is needed and
# `make test` works even without a system `python`. Before the venv exists,
# targets fall back to PYTHON_INTERPRETER.
CONDA ?= $(or $(CONDA_EXE),conda)
VENV_PYTHON := $(abspath $(VENV_DIR))/bin/python
PY = $(if $(wildcard $(VENV_PYTHON)),$(VENV_PYTHON),$(PYTHON_INTERPRETER))

# Code lives in core/, preprocessing/ and modeling/ at the repository root, so
# the project directory is wherever this Makefile is.
MAKEFILE_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
PROJECT_DIRECTORY := $(abspath $(MAKEFILE_DIR))


############################## Training Globals ################################

# Raw Mendeley download (AKI-fUTI, DOI 10.17632/9h8vxc5cyy.1). Copy the
# .xlsx into data/raw/ or point RAW_XLSX at it, e.g.
#   make data_gen RAW_XLSX=/mnt/c/Users/<you>/Downloads/Data_sharing_AKI_UTI.xlsx
RAW_XLSX ?= ./data/raw/Data_sharing_AKI_UTI.xlsx

# Define variables for looping
OUTCOMES = aki
PIPELINES = orig orig_rfe
SCORING = average_precision
PRETRAINED ?= 0# 0 if you want to train the models, 1 if calibrate pretrained

# Metric used to pick the best model for explanations and predictions.
# With use_kfold = True in core/config.py, use "K-Fold Average Precision".
SELECT_METRIC = K-Fold Average Precision

############################## Ablation Globals ################################

# Model(s) and base pipeline(s) re-trained without `ablation_features`
# (core/config.py). Results go to the "<outcome>_ablation_model" experiment.
ABLATION_MODELS = lr
ABLATION_PIPELINES = orig_ablation

############################# Production Globals ###############################

# Model outcome variable used in production
EXPLAN_OUTCOME = aki# explainer outcome variable
PROD_OUTCOME = aki# production outcome variable


# ------------------------------------------------------------------------------
# COMMANDS
# ------------------------------------------------------------------------------

## Interactively set project name, Python version, environments and outcomes
.PHONY: init_config
init_config:
	$(PY) scripts/init_config.py

.PHONY: check_vars
check_vars:
	@echo "Dummy configuration detected."
	@echo ""
	@echo "Please update the following variables in your Makefile before proceeding:"
	@echo " - PROJECT_NAME"
	@echo " - PYTHON_VERSION"
	@echo " - VENV_DIR"
	@echo " - CONDA_ENV_NAME"
	@echo " - OUTCOMES"
	@echo " - PIPELINES"
	@echo " - SCORING"
	@echo " - SELECT_METRIC"
	@echo " - EXPLAN_OUTCOME"
	@echo " - PROD_OUTCOME"
	@echo ""
	@echo "Also review the Training Settings block in core/config.py"
	@echo "(stratify_cols, use_kfold, calibrate, optimize_threshold, ablation_features)."

## Create the conda env at PYTHON_VERSION (skipped if it already exists)
.PHONY: create_conda_env
create_conda_env:
	@if $(CONDA) env list | awk '{print $$1}' | grep -qx "$(CONDA_ENV_NAME)"; then \
		echo "Conda env '$(CONDA_ENV_NAME)' already exists."; \
	else \
		echo "Creating conda env '$(CONDA_ENV_NAME)' with Python $(PYTHON_VERSION)..."; \
		$(CONDA) create -y -n $(CONDA_ENV_NAME) python=$(PYTHON_VERSION); \
	fi

## Print how to activate the conda environment
activate_conda_env:
	@echo "Run 'conda activate $(CONDA_ENV_NAME)' to activate the conda environment"

## Create VENV_DIR from the conda env's Python (skipped if it already exists)
.PHONY: create_venv
create_venv: create_conda_env
	@if [ -x "$(VENV_PYTHON)" ]; then \
		echo "Virtual environment '$(VENV_DIR)' already exists ($$($(VENV_PYTHON) --version))."; \
	else \
		CONDA_PY=$$($(CONDA) run -n $(CONDA_ENV_NAME) python -c "import sys; print(sys.executable)" | tail -n 1); \
		echo "Creating '$(VENV_DIR)' from $$CONDA_PY"; \
		"$$CONDA_PY" -m venv "$(VENV_DIR)" && \
		echo "Virtual environment created: $$($(VENV_PYTHON) --version)"; \
	fi

## Print how to activate the virtual environment
activate_venv:
	@echo "Run 'conda deactivate' to leave any active conda env, then"
	@echo "    source $(VENV_DIR)/bin/activate"
	@echo "(Make targets already use $(VENV_DIR) without activating it.)"

## Remove the virtual environment
clean_venv:
	rm -rf $(VENV_DIR)
	@echo "Virtual environment removed"

## Folders + conda env + venv + all requirements, in one step
.PHONY: setup_dir_venv
setup_dir_venv: create_folders create_venv
	$(MAKE) --no-print-directory requirements_dev
	@echo ""
	@echo "Setup complete. Run 'make test' to check, or activate with:"
	@echo "    source $(VENV_DIR)/bin/activate"

## Delete the venv and rebuild it from scratch (clean install)
.PHONY: fresh_venv
fresh_venv: clean_venv
	$(MAKE) --no-print-directory setup_dir_venv

## Install Python Dependencies
.PHONY: requirements
requirements:
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements.txt

## Install development tools (tests, formatting, notebook hooks)
.PHONY: requirements_dev
requirements_dev: requirements
	$(PY) -m pip install -r requirements-dev.txt
	git config core.hooksPath .githooks
	$(PY) -m nbstripout --install --attributes .gitattributes
	@echo "Notebook outputs will be stripped on commit."

## Run the unit tests
.PHONY: test
test:
	$(PY) -m pytest unittests

## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


#################################################################################
# Instantiate MLFlow                                                            #
#################################################################################

## Start the MLflow UI on port 5501
.PHONY: mlflow_ui
mlflow_ui:
	$(PY) -m mlflow ui --backend-store-uri mlruns --host 0.0.0.0 --port 5501

#################################################################################
# PROJECT RULES                                                                 #
#################################################################################

## Remove the whole data/ directory
clean_dir:
	@echo "Cleaning directory..."
	rm -rf data/

## Remove processed data only (keeps data/raw)
.PHONY: clean_data
clean_data:
	find data/processed -type f \( -name "*.parquet" -o -name "*.csv" -o -name "*.txt" \) -delete

## Create the standard folder structure
.PHONY: create_folders
create_folders:
# Create data subdirectories
	mkdir -p data/external data/interim data/processed data/raw data/processed/inference
	touch data/interim/.gitkeep
	touch data/processed/.gitkeep
	touch data/processed/inference/.gitkeep

# Create models subdirectories for each outcome
	@for outcome in $(OUTCOMES); do \
		mkdir -p models/results/$$outcome; \
		mkdir -p models/eval/$$outcome; \
	done

################################################################################
################################### Training ###################################
####################### Preprocessing (+) Dataprep Pipeline ####################
################################################################################

## Read the raw Mendeley .xlsx and save it as Parquet (+ CSV backup)
.PHONY: data_gen
data_gen:
	$(PY) $(PROJECT_DIRECTORY)/preprocessing/data_gen.py \
		--input-file "$(RAW_XLSX)" \
		--output-data-file ./data/raw/df.parquet

.PHONY: data_prep_preprocessing_training
data_prep_preprocessing_training:
	$(PY) $(PROJECT_DIRECTORY)/preprocessing/preprocessing.py \
	--input-data-file ./data/raw/df.parquet \
	--output-data-file ./data/processed/df_sans_zero_missing.parquet \
	--stage training \
	--data-path ./data/processed

.PHONY: feat_gen_training
feat_gen_training:
	$(PY) $(PROJECT_DIRECTORY)/preprocessing/feat_gen.py \
	--input-data-file ./data/processed/df_sans_zero_missing.parquet \
	--stage training \
	--data-path ./data/processed

## Generate data, preprocess it and build features
preproc_pipeline: data_gen data_prep_preprocessing_training feat_gen_training

################################################################################
################################# Training #####################################
########################## RFE, Imb Learn Models ###############################
################################################################################

# $(call train_model,<model-type>,<pipelines>)
# Trains one model type across every outcome and pipeline and tees the log to
# models/results/<outcome>/<model>_<pipeline>[_prefit].txt
define train_model
	@echo "Pretrained is set to: $(PRETRAINED)"
	@for outcome in $(OUTCOMES); do \
		for pipeline in $(2); do \
			mkdir -p models/results/$$outcome; \
			"$(PY)" $(PROJECT_DIRECTORY)/modeling/train.py \
				--model-type $(1) \
				--pipeline-type "$$pipeline" \
				--labels-path ./data/processed/y_$$outcome.parquet \
				--outcome "$$outcome" \
				--pretrained "$(PRETRAINED)" \
				--scoring "$(SCORING)" \
				2>&1 | tee models/results/$$outcome/$(1)_$$pipeline$$( [ "$(PRETRAINED)" -eq 1 ] && echo "_prefit" ).txt; \
		done; \
	done
endef

# $(call eval_model,<model-type>,<pipelines>)
define eval_model
	@for outcome in $(OUTCOMES); do \
		for pipeline in $(2); do \
			mkdir -p models/eval/$$outcome; \
			$(PY) $(PROJECT_DIRECTORY)/modeling/evaluation.py \
			--model-type $(1) \
			--pipeline-type $$pipeline \
			--labels-path ./data/processed/y_$$outcome.parquet \
			--outcome $$outcome \
			--scoring $(SCORING) 2>&1 | tee models/eval/$$outcome/$(1)_eval_$$pipeline.txt; \
		done; \
	done
endef

train_logistic_regression:
	$(call train_model,lr,$(PIPELINES))

train_random_forest:
	$(call train_model,rf,$(PIPELINES))

train_xgboost:
	$(call train_model,xgb,$(PIPELINES))

train_catboost:
	$(call train_model,cat,$(PIPELINES))

## Train every model type across all outcomes and pipelines
train_all_models: train_logistic_regression train_random_forest train_xgboost train_catboost

################################################################################
############################### Model Evaluation ###############################
################################################################################

eval_logistic_regression:
	$(call eval_model,lr,$(PIPELINES))

eval_random_forest:
	$(call eval_model,rf,$(PIPELINES))

eval_xgboost:
	$(call eval_model,xgb,$(PIPELINES))

eval_catboost:
	$(call eval_model,cat,$(PIPELINES))

## Evaluate every trained model
eval_all_models: eval_logistic_regression eval_random_forest eval_xgboost eval_catboost

################################################################################
################### Train and Evaluate All Models Pipeline #####################
################################################################################

## Train and evaluate all models
train_eval_pipeline: train_all_models eval_all_models

## Run preprocessing, training and evaluation end to end
.PHONY: preproc_train_eval
preproc_train_eval: preproc_pipeline train_eval_pipeline

################################################################################
############################## Dashboard Export ################################
################################################################################

## Export OOF predictions, thresholds and summaries to reports/dashboard/ (read by flask_apps)
.PHONY: export_dashboard
export_dashboard:
	$(PY) modeling/export_dashboard.py \
		--select-metric "$(SELECT_METRIC)" \
		--output-dir ./reports/dashboard

################################################################################
############################# Feature Ablation #################################
################################################################################

## Retrain/evaluate ABLATION_MODELS without the features in `ablation_features`
.PHONY: ablation
ablation:
	@for model in $(ABLATION_MODELS); do \
		$(MAKE) --no-print-directory _ablation_one MODEL=$$model; \
	done

.PHONY: _ablation_one
_ablation_one:
	$(call train_model,$(MODEL),$(ABLATION_PIPELINES))
	$(call eval_model,$(MODEL),$(ABLATION_PIPELINES))

################################################################################
#################### Best Model Explainer and Explanations #####################
################################################################################

.PHONY: model_explainer
model_explainer:
	@for outcome in $(EXPLAN_OUTCOME); do \
		$(PY) $(PROJECT_DIRECTORY)/modeling/explainer.py \
			--features-path ./data/processed/X.parquet \
			--outcome $$outcome \
			--metric-name "$(SELECT_METRIC)" \
			--mode max; \
	done

.PHONY: model_explanations_training
model_explanations_training:
	@for outcome in $(EXPLAN_OUTCOME); do \
		$(PY) $(PROJECT_DIRECTORY)/modeling/explanations_training.py \
			--features-path ./data/processed/X.parquet \
			--labels-path ./data/processed/y_$$outcome.parquet \
			--outcome $$outcome \
			--metric-name "$(SELECT_METRIC)" \
			--mode max \
			--top-n 5 \
			--shap-val-flag 1 \
			--explanations-path ./data/processed/shap_predictions_$$outcome.csv; \
	done

## Build the SHAP explainer for the best model and explain the holdout set
model_explaining_training: model_explainer model_explanations_training

.PHONY: model_explanations_inference
model_explanations_inference:
	@for outcome in $(EXPLAN_OUTCOME); do \
		$(PY) $(PROJECT_DIRECTORY)/modeling/explanations_inference.py \
			--features-path ./data/processed/inference/X.parquet \
			--outcome $$outcome \
			--metric-name "$(SELECT_METRIC)" \
			--mode max \
			--top-n 5 \
			--shap-val-flag 1 \
			--explanations-path ./data/processed/inference/shap_predictions_$$outcome.csv; \
	done

################################################################################
################################# Production ###################################
############################### Model Predict ##################################
################################################################################

.PHONY: data_prep_preprocessing_inference
data_prep_preprocessing_inference:
	$(PY) $(PROJECT_DIRECTORY)/preprocessing/preprocessing.py \
	--input-data-file ./data/raw/df.parquet \
	--output-data-file ./data/processed/inference/df_inference_process.parquet \
	--stage inference \
	--data-path ./data/processed

.PHONY: feat_gen_inference
feat_gen_inference:
	$(PY) $(PROJECT_DIRECTORY)/preprocessing/feat_gen.py \
	--input-data-file ./data/processed/inference/df_inference_process.parquet \
	--stage inference \
	--data-path ./data/processed/inference

## Predict with the best model on data/processed/inference/X.parquet
.PHONY: predict
predict:
	@for outcome in $(PROD_OUTCOME); do \
		$(PY) $(PROJECT_DIRECTORY)/modeling/predict.py \
			--input-data-file data/processed/inference/X.parquet \
			--predictions-path ./data/processed/inference/predictions_$$outcome.csv \
			--outcome $$outcome \
			--metric-name "$(SELECT_METRIC)" \
			--mode max; \
	done


################################################################################
###################### Preprocessing (+) Inference Pipeline ####################
################################################################################

## Preprocess and build features for inference data
.PHONY: preproc_pipeline_inf
preproc_pipeline_inf: data_prep_preprocessing_inference feat_gen_inference

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n(?:(?!## )[^\n]*\n)*?([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:30}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

## Show this help
help:
	@$(PY) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
