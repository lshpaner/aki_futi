import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.functions import (
    drop_features_from_preprocessor,
    experiment_name_for,
    resolve_pipeline_type,
)


def test_resolve_pipeline_type():
    assert resolve_pipeline_type("orig") == ("orig", False)
    assert resolve_pipeline_type("smote_rfe") == ("smote_rfe", False)
    assert resolve_pipeline_type("orig_ablation") == ("orig", True)
    assert resolve_pipeline_type("under_rfe_ablation") == ("under_rfe", True)


def test_experiment_name_for():
    assert experiment_name_for("income") == "income_model"
    assert experiment_name_for("income", ablation=True) == "income_ablation_model"


def _steps():
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["age", "hours"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["race", "sex"]),
        ],
        remainder="passthrough",
    )
    return [("Preprocessor", pre)]


def test_drop_features_from_preprocessor_removes_columns():
    steps = _steps()
    new_steps = drop_features_from_preprocessor(steps, ["race", "hours"])

    new_pre = new_steps[0][1]
    cols = {name: c for name, _, c in new_pre.transformers}
    assert cols == {"num": ["age"], "cat": ["sex"]}
    assert new_pre.remainder == "drop"

    # original is untouched
    orig_cols = {name: c for name, _, c in steps[0][1].transformers}
    assert orig_cols == {"num": ["age", "hours"], "cat": ["race", "sex"]}


def test_ablated_pipeline_ignores_dropped_columns():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "age": rng.normal(size=60),
            "hours": rng.normal(size=60),
            "race": rng.choice(["a", "b"], size=60),
            "sex": rng.choice(["m", "f"], size=60),
        }
    )
    y = rng.integers(0, 2, size=60)

    steps = drop_features_from_preprocessor(_steps(), ["race"])
    pipe = Pipeline(steps + [("lr", LogisticRegression())]).fit(X, y)

    names = pipe[:-1].get_feature_names_out()
    assert not any("race" in n for n in names)
    assert any("sex" in n for n in names)
