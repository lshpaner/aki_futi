################################################################################
######################### Import Requisite Libraries ###########################
import os
import typer
import pandas as pd

# import pickling scripts
from model_tuner.pickleObjects import dumpObjects

################################################################################

from core.constants import (
    var_index,
    preproc_run_name,
    exp_artifact_name,
    miss_col_thresh,
    rename_map,
    decimal_comma_cols,
    leakage_cols,
    uncertain_timing_cols,
    redundant_cols,
    include_uncertain_cols,
)

# import all user-defined functions and constants
from core.functions import (
    mlflow_dumpArtifact,
    mlflow_loadArtifact,
    safe_to_numeric,
)

app = typer.Typer()


@app.command()
def main(
    input_data_file: str = "./data/raw/df.parquet",
    output_data_file: str = "./data/processed/df_sans_zero_missing.parquet",
    stage: str = "training",
    data_path: str = "./data/processed",
):
    """
    Main script execution replacing sys.argv with typer.

    Args:
        input_data_file (str): Path to the input parquet file.
        output_data_file (str): Path to save the processed parquet file.
        stage (str): Processing stage (e.g., 'training' or 'inference').
    """
    ############################################################################
    # Step 1. Read the input data file
    ############################################################################

    df = pd.read_parquet(input_data_file)

    # Set index if not already set
    if df.index.name != var_index:
        try:
            df.set_index(var_index, inplace=True)
            print(f"Index set to '{var_index}'.")
        except KeyError:
            print(
                f"Warning: '{var_index}' not found in columns - "
                "proceeding with default integer index."
            )
    else:
        print(f"Index '{var_index}' already set - skipping.")

    ############################################################################
    # Step 1b. Clean Column Names
    ############################################################################
    # The raw headers carry trailing spaces ("AKI ", "Refill >2sec ") and
    # Italian/clinical shorthand. Strip them and rename to snake_case.
    ############################################################################

    df.columns = df.columns.str.strip()
    unmapped = [col for col in df.columns if col not in rename_map]
    if unmapped:
        print(f"Warning: columns without a rename entry: {unmapped}")
    df = df.rename(columns=rename_map)

    ############################################################################
    # Step 1c. Fix Decimal Commas
    ############################################################################
    # Some lab and weight cells were typed as "4,7" instead of 4.7, so these
    # columns load as text. Swap the comma and convert to float.
    ############################################################################

    for col in decimal_comma_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].astype("string").str.replace(",", ".", regex=False),
                errors="coerce",
            ).astype("float64")

    if stage == "training":

        df_object = df.select_dtypes("object")
        print()
        print(
            "The following columns have strings and may need to be removed from "
            "modeling and/or otherwise transformed with `categorical_transformer` "
            f"\nas handled accordingly in the `config.py` file. This list is stored "
            f"as an artifact in MLflow for future reference if necessary for "
            f"retrieval at a later time. \n \n"
            f"There are {df_object.shape[1]} string columns:\n \n"
            f"{df_object.columns.to_list()}. \n "
        )

        ########################################################################
        # Step 2. String Columns Handling
        ########################################################################
        # String columns are identified and should be removed before modeling
        # because machine learning models typically require numerical inputs.
        # Keeping string columns in the dataset may lead to errors or
        # unintended behavior unless explicitly encoded.
        #
        # To ensure consistency between training and inference,
        # we save the list of string columns and track it using MLflow.
        ########################################################################

        # Extract column names to a list
        string_cols_list = df_object.columns.to_list()

        ########################################################################
        # Step 3. Save and Log String Column List
        ########################################################################
        # Save the list of string columns for consistency across training and
        # inference and log them in MLflow for reproducibility.
        # This list of string columns is dumped (stored) only to inform of what
        # the string columns are; no further action is taken; we do not need to
        # load this list into production, since it is only there for us to
        # see what the columns are.
        ########################################################################

        # Dump the string_cols_list into a pickle file for future reference
        dumpObjects(
            string_cols_list,
            os.path.join(data_path, "string_cols_list.pkl"),
        )

        # Log the string column list as an artifact in MLflow
        mlflow_dumpArtifact(
            experiment_name=exp_artifact_name,
            run_name=preproc_run_name,
            obj_name="string_cols_list",
            obj=string_cols_list,
        )

    ############################################################################
    # Step 4. Ensure Numeric Data
    ############################################################################
    # Convert any possible numeric values that may have been incorrectly
    # classified as non-numeric.
    ############################################################################

    df = df.apply(lambda x: safe_to_numeric(x))

    ############################################################################
    # Step 5. Drop Leakage, Redundant and Uncertain-Timing Columns
    ############################################################################
    # leakage_cols: the AKI definition itself (creatinine, AKI stage) or
    #   information gathered after admission (VCUG, post-workup CAKUT, LOS).
    # redundant_cols: duplicates of a kept column or too sparse.
    # uncertain_timing_cols: kept only when include_uncertain_cols is True
    #   (sensitivity analysis). See references/feature_decisions.md.
    ############################################################################

    drop_cols = leakage_cols + redundant_cols
    if not include_uncertain_cols:
        drop_cols = drop_cols + uncertain_timing_cols

    drop_cols = [col for col in drop_cols if col in df.columns]
    df = df.drop(columns=drop_cols)
    print(f"Dropped {len(drop_cols)} leakage/redundant/uncertain columns.")
    print(f"Remaining columns ({df.shape[1]}): {df.columns.to_list()}")

    ################################################################################
    # Step 7. Zero Variance Columns
    ################################################################################

    # Select only numeric columns s/t .var() can be applied since you can only
    # call this function on numeric columns; otherwise, if you include a mix
    # (object and numeric), it will throw the following FutureWarning:
    # Dropping of nuisance columns in DataFrame reductions
    # (with 'numeric_only=None') is deprecated; in a future version this will
    # raise TypeError.  Select only valid columns before calling the reduction.

    ################################################################################

    if stage == "training":
        # Extract numeric columns to compute variance and identify
        # zero-variance features
        numeric_cols = df.select_dtypes(include=["number"]).columns
        var_indf = df[numeric_cols].var()

        # identify zero variance columns
        zero_var = var_indf[var_indf == 0]
        # capture zero-variance cols in list
        zero_varlist_list = list(zero_var.index)

        print("*" * 80)
        print(f"Zero-variance columns: {zero_varlist_list}")
        print("*" * 80)

        ########################################################################
        # Step 8. Save and Log Zero Variance Columns List
        ########################################################################
        # Save the list of string columns for consistency across training and
        # inference and log them in MLflow for reproducibility.
        ########################################################################

        dumpObjects(
            zero_varlist_list,
            os.path.join(data_path, "zero_varlist_list.pkl"),
        )

        mlflow_dumpArtifact(
            experiment_name=exp_artifact_name,
            run_name=preproc_run_name,
            obj_name="zero_varlist_list",
            obj=zero_varlist_list,
        )

    if stage == "inference":

        ########################################################################
        # Load Previously Saved Zero Variance Columns List
        ########################################################################

        # load zero_var_list
        zero_varlist_list = mlflow_loadArtifact(
            experiment_name=exp_artifact_name,
            run_name=preproc_run_name,
            obj_name="zero_varlist_list",
        )

    ########################################################################
    # Step 9. Remove zero variance cols from main df, and assign to new var
    # df_sans_zero
    ########################################################################
    df_sans_zero = df.drop(columns=zero_varlist_list)

    print(f"Sans Zero Var Shape: {df_sans_zero.shape}")

    print()
    print(f"Original shape: {df.shape[1]} columns.")
    print(f"Reduced by {df.shape[1]-df_sans_zero.shape[1]} zero variance columns.")
    print(f"Now there are {df_sans_zero.shape[1]} columns.")
    print()

    ############################################################################
    # Step 10. Handle Missing Data
    ############################################################################

    # Calculate the percentage of missing values for each column in df_sans_zero
    # 1. df_sans_zero.isnull().sum() counts the number of missing values in each
    #    column.
    # 2. len(df_sans_zero) gives the total number of rows in the DataFrame.
    # 3. Dividing the number of missing values by the total number of rows gives
    #    the proportion of missing values.
    # 4. Multiplying by 100 converts this proportion into a percentage.

    if stage == "training":

        """
        Process Description: Handling Missing Data in a Dataset

        1. Identifying Missing Data by Column

        The first step in handling missing data involves calculating the
        percentage of missing values for each column in the dataset. This helps
        visualize the distribution of missing values and determine a reasonable
        threshold for column retention.
        """

        # Compute the percentage of missing values for each column
        perc_missing_vals_per_col = (
            df_sans_zero.isnull().sum() / len(df_sans_zero)
        ) * 100

        # Select columns at or below miss_col_thresh % missing.
        """
        Filtering Columns Based on Missing Data Threshold

        Columns with more than miss_col_thresh % missing values were flagged for potential 
        removal, while those with a lower percentage were retained for further 
        analysis.

        After visualizing the missing data distribution, columns where more than 
        miss_col_thresh % of values are missing are removed.

        """
        perc_below_indiv = perc_missing_vals_per_col[
            perc_missing_vals_per_col <= miss_col_thresh
        ].index.tolist()

        # Dump the perc_below_indiv into a pickle file
        dumpObjects(
            perc_below_indiv,
            os.path.join(data_path, "perc_below_indiv.pkl"),
        )

        mlflow_dumpArtifact(
            experiment_name=exp_artifact_name,
            run_name=preproc_run_name,
            obj_name="perc_below_indiv",
            obj=perc_below_indiv,
        )

    if stage == "inference":

        ########################################################################
        # Load Previously Saved Percentage Below Threshold List
        ########################################################################

        # load perc_below_indiv
        perc_below_indiv = mlflow_loadArtifact(
            experiment_name=exp_artifact_name,
            run_name=preproc_run_name,
            obj_name="perc_below_indiv",
        )

    # Keep only columns at or below miss_col_thresh % missing.
    df_sans_zero_missing = df_sans_zero.loc[:, perc_below_indiv]

    print(f"Sans Zero / {miss_col_thresh}% Missing Data: {df_sans_zero_missing.shape}")

    ############################################################################
    # Step 11. Row-level Filtering
    ############################################################################
    # No rows are removed: every child in the cohort has the outcome and the
    # remaining missingness is handled by imputation inside the CV folds.
    ############################################################################

    ############################################################################
    # Step 13. Save Processed Data
    ############################################################################

    # Save out the dataframe to parquet file
    print(df_sans_zero_missing.shape)
    df_sans_zero_missing.reset_index().to_parquet(output_data_file)


if __name__ == "__main__":
    app()
