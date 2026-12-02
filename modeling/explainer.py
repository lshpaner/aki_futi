################################################################################
# STEP 1: Import Required Libraries and Modules
################################################################################

# Import standard libraries, third-party tools, and custom modules for data
# processing, modeling, and SHAP analysis
import typer
import pandas as pd
from core.functions import (
    mlflow_load_model,
    mlflow_dumpArtifact,
    get_model_pipeline,
    build_shap_explainer,
)
from core.config import features_path as default_features_path, rstate

from modeling.predict import find_best_model
from core.constants import (
    shap_artifact_name,
    shap_artifacts_data,
    shap_run_name,
    target_outcome,
)

app = typer.Typer()


@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    features_path: str = str(default_features_path),  # background data for SHAP
    outcome: str = target_outcome,
    metric_name: str = "valid Average Precision",  # Metric to select the best model
    background_size: int = 100,  # rows sampled as SHAP background data
    mode: str = "max",  # max for metrics where higher is better, min otherwise
    # -----------------------------------------
):

    ################################################################################
    # STEP 2: Define Experiment and Model Parameters
    ################################################################################
    # Set up the experiment name based on the outcome variable and retrieve
    # estimator details

    experiment_name = f"{outcome}_model"

    ################################################################################
    # STEP 3: Identify and Load the Best Model from MLflow
    ################################################################################
    # Find the best model run based on the specified metric and load it from MLflow

    run_name, estimator_name = find_best_model(
        experiment_name,
        metric_name,
        mode=mode,
    )
    model_name = f"{estimator_name}_{outcome}"
    model = mlflow_load_model(experiment_name, run_name, model_name)

    ################################################################################
    # STEP 4: Extract the Complete Pipeline from the Trained Model
    ################################################################################
    # Works for calibrated (CalibratedClassifierCV-wrapped) and uncalibrated
    # models alike

    pipeline = get_model_pipeline(model)

    ################################################################################
    # STEP 5: Isolate the Final Classifier and Build Background Data
    ################################################################################
    # The explainer operates on transformed features (after preprocessing and
    # feature selection), matching how explanations_*.py call it.

    final_model = pipeline[-1]

    X = pd.read_parquet(features_path)
    X_background = X.sample(n=min(background_size, len(X)), random_state=rstate)
    X_background = model.get_preprocessing_and_feature_selection_pipeline().transform(
        X_background
    )

    ################################################################################
    # STEP 6: Create SHAP Explainer for Model Interpretability
    ################################################################################
    # TreeExplainer for tree ensembles, LinearExplainer for linear models, and
    # a model-agnostic explainer otherwise (see core.functions)

    explainer = build_shap_explainer(final_model, X_background)
    print(f"Using {type(explainer).__name__} for {type(final_model).__name__}")

    ################################################################################
    # STEP 7: Persist SHAP Explainer for Future Use
    ################################################################################
    # Save the SHAP explainer locally as a pickle file

    # Log the SHAP explainer as an MLflow artifact for tracking and reproducibility
    mlflow_dumpArtifact(
        experiment_name=shap_artifact_name,
        run_name=shap_run_name,
        obj_name="explainer",
        obj=explainer,
        artifacts_data_path=shap_artifacts_data,
    )


if __name__ == "__main__":
    app()
