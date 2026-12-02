#!/usr/bin/env python3
"""
data_gen.py
-----------
Reads the AKI-fUTI dataset (Marzuillo et al., Mendeley Data,
DOI 10.17632/9h8vxc5cyy.1) from the downloaded .xlsx and saves it as Parquet
(plus an optional CSV backup) under data/raw. No cleaning happens here;
renaming, type fixes and column selection live in preprocessing.py.

Mendeley Data has no direct-download URL, so download the file from
https://data.mendeley.com/datasets/9h8vxc5cyy/1 first.

Example usage:
    python preprocessing/data_gen.py \
        --input-file ./data/raw/Data_sharing_AKI_UTI.xlsx \
        --output-data-file ./data/raw/df.parquet
"""

import os
import typer
import pandas as pd
from eda_toolkit import add_ids

from core.constants import var_index

app = typer.Typer(add_completion=False)


@app.command()
def main(
    input_file: str = "./data/raw/Data_sharing_AKI_UTI.xlsx",
    output_data_file: str = "./data/raw/df.parquet",
    sheet_name: str = "Foglio1",
    csv_backup: bool = True,
):
    """
    Read the AKI-fUTI .xlsx and save to Parquet and optional CSV.

    Parameters
    ----------
    input_file : str
        Path to the .xlsx downloaded from Mendeley Data.
    output_data_file : str
        Path where the Parquet file will be saved.
    sheet_name : str
        Worksheet holding the data ("Foglio1" in the shared file).
    csv_backup : bool, optional
        Whether to also save a CSV backup in the same directory.
    """

    typer.echo(f"Reading {input_file} (sheet '{sheet_name}')...")
    df = pd.read_excel(input_file, sheet_name=sheet_name)
    typer.echo(f"Loaded {df.shape[0]} rows x {df.shape[1]} columns.")

    ## Some cells hold decimal-comma strings ("4,7") next to floats, which
    ## Parquet cannot store in one column. Keep them as nullable strings here;
    ## preprocessing.py converts them to numbers.
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].astype("string")

    ## The raw file has no patient identifier, so add a reproducible one
    df = add_ids(
        df=df,
        id_colname=var_index,
        num_digits=9,
        seed=111,
        set_as_index=True,
    )

    ## Ensure the output directory exists
    os.makedirs(os.path.dirname(output_data_file), exist_ok=True)

    ## Save Parquet file (keep the id index so rows stay traceable)
    df.to_parquet(output_data_file, index=True)
    typer.echo(f"Saved dataset to {output_data_file}")

    ## Optionally save CSV backup
    if csv_backup:
        csv_path = os.path.splitext(output_data_file)[0] + ".csv"
        df.to_csv(csv_path, index=True)
        typer.echo(f"Saved CSV backup to {csv_path}")

    typer.echo("Data generation complete.")


if __name__ == "__main__":
    app()
