import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from core.functions import (
    PositiveClassProba,
    build_shap_explainer,
    get_model_pipeline,
    is_tree_model,
    positive_class_shap_values,
)


class _FakeModel:
    def __init__(self, estimator):
        self.estimator = estimator


def _pipe():
    return Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression())])


def test_get_model_pipeline_uncalibrated():
    pipe = _pipe()
    assert get_model_pipeline(_FakeModel(pipe)) is pipe


def test_get_model_pipeline_calibrated():
    pipe = _pipe()
    calibrated = CalibratedClassifierCV(estimator=pipe)
    assert get_model_pipeline(_FakeModel(calibrated)) is pipe


def test_get_model_pipeline_calibrated_frozen():
    frozen = pytest.importorskip("sklearn.frozen")
    pipe = _pipe()
    calibrated = CalibratedClassifierCV(estimator=frozen.FrozenEstimator(pipe))
    assert get_model_pipeline(_FakeModel(calibrated)) is pipe


def test_get_model_pipeline_rejects_other():
    with pytest.raises(TypeError):
        get_model_pipeline(_FakeModel(LogisticRegression()))


@pytest.mark.parametrize(
    "clf, expected",
    [
        (RandomForestClassifier(), True),
        (XGBClassifier(), True),
        (CatBoostClassifier(verbose=0), True),
        (LogisticRegression(), False),
        (SVC(), False),
    ],
)
def test_is_tree_model(clf, expected):
    assert is_tree_model(clf) is expected


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
    y = (X["a"] + rng.normal(scale=0.5, size=80) > 0).astype(int)
    return X, y


def test_build_shap_explainer_picks_by_model_type(data):
    X, y = data
    lr = LogisticRegression().fit(X, y)
    rf = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    svc = SVC(probability=True, random_state=0).fit(X, y)

    assert type(build_shap_explainer(rf, X)).__name__ == "TreeExplainer"
    assert type(build_shap_explainer(lr, X)).__name__ == "LinearExplainer"

    explainer = build_shap_explainer(svc, X.iloc[:20])
    values = positive_class_shap_values(explainer(X.iloc[:5]))
    assert values.shape == (5, 3)


def test_positive_class_shap_values_handles_3d():
    values = np.arange(12).reshape(2, 3, 2)
    out = positive_class_shap_values(values)
    assert out.shape == (2, 3)
    assert (out == values[:, :, 1]).all()


def test_positive_class_proba_is_picklable(data):
    import pickle

    X, y = data
    fn = PositiveClassProba(LogisticRegression().fit(X, y))
    restored = pickle.loads(pickle.dumps(fn))
    assert np.allclose(restored(X), fn(X))
