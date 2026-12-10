"""Medsboost layouts under a memory budget (MedsBoost(layout_memory_gb=...)).

Layouts are built when first drawn and freed and rebuilt past the budget, with the same model as when every
layout stays built.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from MEDS_tabular_automl import medsboost
from MEDS_tabular_automl.medsboost import BinnedMatrix, MedsBoost

pytestmark = pytest.mark.skipif(not medsboost.is_available(), reason=medsboost.NOT_BUILT)

CODES, WINDOWS = 60, 6


def _data(rows, rng):
    """Nested windows of CODES codes (denser for longer windows) plus 5 static columns, with signal."""
    blocks = [
        sp.random(rows, CODES, density=d, format="csc", random_state=rng, dtype=np.float32)
        for d in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4)
    ]
    blocks.append(sp.random(rows, 5, density=0.5, format="csc", random_state=rng, dtype=np.float32))
    X = sp.hstack(blocks).tocsc()
    X.data = np.ceil(X.data * 10)
    z = (X[:, :CODES].sum(axis=1).A1 - X[:, 4 * CODES : 5 * CODES].sum(axis=1).A1) * 0.3
    y = (rng.random(rows) < 1 / (1 + np.exp(-z))).astype(np.float32)
    return X, y


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    slots = np.concatenate([np.tile(np.arange(CODES), WINDOWS), -np.ones(5, int)]).astype(np.int32)
    return _data(3000, rng), _data(800, rng), _data(800, rng), slots


def _fit(data, binned, **kw):
    (X, y), (Xt, yt), _, slots = data
    params = {
        "threads": 2,
        "num_leaves": 15,
        "min_child_samples": 10,
        "max_rounds": 60,
        "early_stopping": 60,
        "layouts": 28,
    }
    m = MedsBoost(**params, **kw)
    if not binned:
        return m.fit(X, y, Xt, yt, slots=slots)
    tr = BinnedMatrix(X.shape[1], **m.binning_params(float(y.mean())))
    tr.add(X)
    tr.finish()
    tu = BinnedMatrix.frozen(tr)
    tu.add(Xt)
    tu.finish()
    return m.fit_binned(tr, y, tu, yt, slots=slots)


@pytest.mark.parametrize("binned", [False, True])
def test_budget_changes_builds_not_the_model(data, binned):
    """With no limit every drawn layout is built once; with a budget that holds one layout they are freed and
    rebuilt.

    The predictions are identical either way.
    """
    Xh = data[2][0]
    unlimited = _fit(data, binned, layout_memory_gb=0)
    tiny = _fit(data, binned, layout_memory_gb=1e-9)
    assert unlimited.info["layout_builds"] <= 28
    assert tiny.info["layout_builds"] > unlimited.info["layout_builds"]
    assert tiny.num_trees == unlimited.num_trees
    np.testing.assert_array_equal(tiny.predict_raw(Xh), unlimited.predict_raw(Xh))
    default = _fit(data, binned)  # the budget from this machine's memory
    np.testing.assert_array_equal(default.predict_raw(Xh), unlimited.predict_raw(Xh))


def test_negative_budget_is_rejected():
    with pytest.raises(ValueError, match="layout_memory_gb"):
        MedsBoost(layout_memory_gb=-1)


def test_default_budget_is_half_the_free_memory(monkeypatch):
    monkeypatch.setattr(medsboost, "memory_limits", lambda: {"cgroup": 10 << 30})
    monkeypatch.setattr(
        medsboost, "_meminfo_kb", lambda key, path="/proc/meminfo": {"VmRSS": 2 << 20}.get(key)
    )
    assert medsboost.default_layout_budget() == 4 << 30  # (10 GB - 2 GB resident) / 2
    monkeypatch.setattr(medsboost, "memory_limits", lambda: {})
    assert medsboost.default_layout_budget() == 0  # no visible limit: no budget
