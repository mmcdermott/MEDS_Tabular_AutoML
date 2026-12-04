"""Histogram precision of medsboost (MedsBoost(precision=...)): both are compiled in, "auto" picks by rows."""

import numpy as np
import pytest
import scipy.sparse as sp

from MEDS_tabular_automl import medsboost
from MEDS_tabular_automl.medsboost import BinnedMatrix, MedsBoost

needs_library = pytest.mark.skipif(not medsboost.is_available(), reason="medsboost is not built")
KW = {"threads": 2, "num_leaves": 15, "min_child_samples": 5, "max_rounds": 40, "early_stopping": 10}


def data(n: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = sp.random(n, 30, density=0.3, format="csc", random_state=seed, dtype=np.float32)
    score = X[:, 0].toarray().ravel() + X[:, 1].toarray().ravel() + rng.normal(0, 0.3, n)
    return X, (score > np.quantile(score, 0.7)).astype(np.float32)


def test_precision_is_validated():
    with pytest.raises(ValueError, match="precision"):
        MedsBoost(precision="half")


@needs_library
@pytest.mark.parametrize("precision", ["float", "double"])
def test_explicit_precision_is_used(precision):
    X, y = data()
    model = MedsBoost(precision=precision, **KW).fit(X[:3000], y[:3000], X[3000:], y[3000:])
    assert model.info["precision"] == model.params["precision"] == precision


@needs_library
def test_float_and_double_train_close_models():
    """On a few thousand rows the two precisions differ only by rounding: nearly the same predictions."""
    X, y = data()
    p = [
        MedsBoost(precision=precision, **KW).fit(X[:3000], y[:3000], X[3000:3500], y[3000:3500])
        for precision in ("float", "double")
    ]
    a, b = (m.predict_proba(X[3500:]) for m in p)
    assert np.corrcoef(a, b)[0, 1] > 0.99


@needs_library
def test_auto_switches_to_double_from_the_row_threshold(monkeypatch):
    X, y = data()
    monkeypatch.setattr(medsboost, "DOUBLE_PRECISION_MIN_ROWS", 3000)
    assert MedsBoost(**KW).fit(X[:2999], y[:2999], X[3000:], y[3000:]).info["precision"] == "float"
    assert MedsBoost(**KW).fit(X[:3000], y[:3000], X[3000:], y[3000:]).info["precision"] == "double"
    # The binned paths count the rows trained on (for fit_binned_rows, the fit rows only).
    tr = BinnedMatrix(30, max_bin=15, threads=2)
    tr.add(X[:3500])
    tr.finish()
    stop = np.arange(3000, 3500)
    model = MedsBoost(**KW).fit_binned_rows(tr, y[:3500], np.arange(2999), stop)
    assert model.info["precision"] == "float"
    model = MedsBoost(**KW).fit_binned_rows(tr, y[:3500], np.arange(3000), stop)
    assert model.info["precision"] == "double"
    # A float fit stays float whatever the rows, and the setting survives a refit.
    model = MedsBoost(precision="float", **KW)
    assert model.fit(X[:3000], y[:3000], X[3000:], y[3000:]).info["precision"] == "float"
    auto = MedsBoost(**KW)
    auto.fit(X[:3000], y[:3000], X[3000:], y[3000:])
    assert auto.fit(X[:1000], y[:1000], X[3000:], y[3000:]).info["precision"] == "float"
