"""Medsboost trained from BinnedMatrix (streamed, binned shard by shard) inputs."""

import numpy as np
import pytest
import scipy.sparse as sp

from MEDS_tabular_automl import medsboost
from MEDS_tabular_automl.medsboost import BinnedMatrix, MedsBoost

pytestmark = pytest.mark.skipif(not medsboost.is_available(), reason="medsboost library not built")

KW = {
    "threads": 2,
    "num_leaves": 15,
    "min_child_samples": 5,
    "max_rounds": 40,
    "early_stopping": 10,
    "seed": 3,
}


def data(n=1500, m=60, seed=0):
    X = sp.random(n, m, density=0.25, format="csr", random_state=seed, dtype=np.float32)
    X.data = np.round(X.data * 20)  # repeated values, like counts
    X.eliminate_zeros()
    s = X[:, 0].toarray().ravel() + X[:, 1].toarray().ravel() - X[:, 2].toarray().ravel()
    y = (s + np.random.default_rng(seed).normal(0, 3, n) > 5).astype(np.float32)
    return X, y


def binned(X, rows, shard, sample_k=4096):
    tr = BinnedMatrix(X.shape[1], max_bin=15, sample_k=sample_k, threads=2)
    for a in range(0, rows, shard):
        tr.add(X[a : min(a + shard, rows)])
    tr.finish()
    return tr


def test_shard_size_does_not_change_the_model():
    X, y = data()
    preds = []
    for shard in (7, 100, 1000):
        tr = binned(X, 1000, shard)
        tu = BinnedMatrix.frozen(tr)
        tu.add(X[1000:1200])
        tu.finish()
        preds.append(MedsBoost(**KW).fit_binned(tr, y[:1000], tu, y[1000:1200]).predict_raw(X[1200:]))
    assert np.array_equal(preds[0], preds[1]) and np.array_equal(preds[0], preds[2])


def test_sampled_bins_train_and_report_sampled_columns():
    X, y = data()
    tr = binned(X, 1000, 128, sample_k=50)
    assert tr.stats["sampled_columns"] > 0
    assert tr.stats["entries"] == X[:1000].nnz
    tu = BinnedMatrix.frozen(tr)
    tu.add(X[1000:1200])
    tu.finish()
    m = MedsBoost(**KW).fit_binned(tr, y[:1000], tu, y[1000:1200])
    full = MedsBoost(**KW).fit(X[:1000], y[:1000], X[1000:1200], y[1000:1200])
    from sklearn.metrics import roc_auc_score

    a, b = (
        roc_auc_score(y[1200:], m.predict_raw(X[1200:])),
        roc_auc_score(y[1200:], full.predict_raw(X[1200:])),
    )
    assert abs(a - b) < 0.05
    assert np.allclose(m.tuning_raw, m.predict_raw(X[1000:1200]))


def test_drop_rare_and_misuse():
    X, y = data()
    tr = binned(X, 1000, 300)
    assert tr.drop_rare(10**9) == 0  # every column unusable
    tu = BinnedMatrix.frozen(tr)
    tu.add(X[1000:1200])
    tu.finish()
    m = MedsBoost(**KW).fit_binned(tr, y[:1000], tu, y[1000:1200])
    assert np.unique(m.predict_raw(X[1200:])).size == 1  # no usable column: constant model
    with pytest.raises(ValueError, match="already used"):
        MedsBoost(**KW).fit_binned(tr, y[:1000], tu, y[1000:1200])
    with pytest.raises(RuntimeError, match="after finish"):
        tr.add(X[:10])
    tr2 = BinnedMatrix(X.shape[1], max_bin=63, threads=2)
    tr2.add(X[:500])
    tr2.finish()
    tu2 = BinnedMatrix.frozen(tr2)
    tu2.add(X[500:600])
    tu2.finish()
    with pytest.raises(ValueError, match="max_bin"):
        MedsBoost(**KW).fit_binned(tr2, y[:500], tu2, y[500:600])


def few_values(n=1500, m=60, seed=0):
    """Data whose columns have a few distinct values: each its own bin, whichever rows the bins come from."""
    X, y = data(n, m, seed)
    X.data = np.ceil(X.data / 4)
    return X, y


def test_fit_binned_rows_equals_fit_on_those_rows_and_keeps_the_matrix():
    X, y = few_values()
    tr = binned(X, 1200, 500)
    stop = np.arange(0, 1200, 7)
    fit = np.setdiff1d(np.arange(1200), stop)
    m1 = MedsBoost(**KW).fit_binned_rows(tr, y[:1200], fit, stop)
    m2 = MedsBoost(**KW).fit(X[fit], y[fit], X[stop], y[stop])
    np.testing.assert_array_equal(m1.predict_raw(X[1200:]), m2.predict_raw(X[1200:]))
    np.testing.assert_allclose(m1.tuning_raw, m2.predict_raw(X[stop]), rtol=1e-12)
    m3 = MedsBoost(**KW).fit_binned_rows(tr, y[:1200], fit[::2], stop)
    assert m3.num_trees > 0 and tr.n_rows == 1200


def test_fit_binned_rows_rejects_bad_rows():
    X, y = few_values()
    tr = binned(X, 1200, 600)
    rows = np.arange(1200)
    for fit, stop in [
        (rows[:1000], rows[999:]),  # overlap
        (rows[:1000][::-1], rows[1000:]),  # not ascending
        (rows[:1000], np.r_[rows[1000:], 1200]),  # out of range
    ]:
        with pytest.raises(ValueError, match="must be"):
            MedsBoost(**KW).fit_binned_rows(tr, y[:1200], fit, stop)
    assert MedsBoost(**KW).fit_binned_rows(tr, y[:1200], rows[:1000], rows[1000:]).num_trees > 0


def test_ensemble_fit_binned_equals_fit_when_bins_agree():
    from MEDS_tabular_automl.medsboost.ensemble import MedsBoostEnsemble

    X, y = few_values()
    groups = np.repeat(np.arange(500), 3)[:1200]
    base = {k: v for k, v in KW.items() if k != "seed"}

    def ensemble():
        return MedsBoostEnsemble(3, [{"num_leaves": 7, "learning_rate": "auto"}, {}], 0.2, base)

    tr = BinnedMatrix(X.shape[1], **ensemble().binning_params(float(y[:1200].mean())))
    tr.add(X[:700])
    tr.add(X[700:1200])
    tr.finish()
    e1 = ensemble().fit_binned(tr, y[:1200], groups)
    e2 = ensemble().fit(X[:1200], y[:1200], groups)
    assert e1.info == e2.info
    np.testing.assert_array_equal(e1.predict_proba(X[1200:]), e2.predict_proba(X[1200:]))
