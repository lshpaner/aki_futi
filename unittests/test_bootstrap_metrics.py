import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from core.functions import (
    bootstrap_metric_ci,
    build_multimodel_performance_table,
    evaluate_kfold_oof,
    get_metric_registry,
    specificity_score,
)


def _data(n=200):
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    y = pd.Series((X["a"] + rng.normal(scale=0.7, size=n) > 0).astype(int))
    X.index = y.index = pd.RangeIndex(100, 100 + n)  # non-default index
    return X, y


def test_specificity_score():
    assert specificity_score([0, 0, 1, 1], [0, 1, 1, 1]) == 0.5
    assert specificity_score([1, 1], [1, 1]) == 0.0


def test_evaluate_kfold_oof_preserves_index_and_fills_all_rows():
    X, y = _data()
    out = evaluate_kfold_oof(LogisticRegression(), X, y, n_splits=5)

    assert out["y_prob_oof"].index.equals(y.index)
    assert out["y_prob_oof"].notna().all()
    assert (out["y_true_oof"] == y).all()
    assert set(out["y_pred_oof"].unique()) <= {0, 1}


def test_bootstrap_ci_brackets_point_estimate():
    X, y = _data()
    out = evaluate_kfold_oof(LogisticRegression(), X, y, n_splits=5)
    yt, yp, yhat = out["y_true_oof"], out["y_prob_oof"], out["y_pred_oof"]

    point = get_metric_registry()["roc_auc"](yt, yp, yhat)
    low, high = bootstrap_metric_ci(
        yt, yp, yhat, "roc_auc", n_bootstrap=200, rng=np.random.default_rng(0)
    )
    assert low <= point <= high


def test_build_multimodel_performance_table_shape():
    X, y = _data()
    out = evaluate_kfold_oof(LogisticRegression(), X, y, n_splits=5)
    models = {"lr": {"y_prob": out["y_prob_oof"], "y_pred": out["y_pred_oof"]}}

    table = build_multimodel_performance_table(
        out["y_true_oof"], models, metrics=["roc_auc", "recall"], n_bootstrap=50
    )
    assert list(table.columns) == ["Model", "Metric", "Point Estimate", "95% CI"]
    assert len(table) == 2
