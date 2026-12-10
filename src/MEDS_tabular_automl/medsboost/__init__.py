"""medsboost: gradient-boosted trees for wide, sparse tabularized data (binary classification).

The same algorithm as LightGBM in MEDS-Tab's configuration (Newton boosting on the logistic loss,
per-feature histograms, leaf-wise growth, `min_child_samples` / `lambda_l2` constraints, bagging, early
stopping on tuning log-loss), engineered for matrices with ~1e5 columns and ~1e3 non-zeros per row: absent
entries are never stored or scanned, features that can no longer split in a node are dropped from it and its
descendants, and each split is one parallel pass. Columns can be grouped into "slots" (one code and
aggregation, all windows); each tree then uses one column per slot, drawn from precomputed layouts.

The C++ library (csrc/medsboost) is built into this package as ``_medsboost`` when MEDS-Tab is installed
with a C++17 compiler and OpenMP; nothing loads it unless this module is used. Until MEDS-Tab 0.4.1 it was
called sparsegb.

Examples:
    >>> from sklearn.metrics import roc_auc_score
    >>> X = sp.random(600, 40, density=0.3, format="csc", random_state=0, dtype=np.float32)
    >>> y = (X[:, 0].toarray().ravel() + X[:, 1].toarray().ravel() > 0.6).astype(np.float32)
    >>> model = MedsBoost(threads=2, num_leaves=15, min_child_samples=5, max_rounds=40, early_stopping=10)
    >>> model = model.fit(X[:400], y[:400], X[400:500], y[400:500])
    >>> p = model.predict_proba(X[500:])
    >>> p.shape, bool(((p > 0) & (p < 1)).all())
    ((100,), True)
    >>> bool(roc_auc_score(y[500:], p) > 0.9)
    True
    >>> with tempfile.TemporaryDirectory() as d:
    ...     model.save(Path(d) / "model.txt")
    ...     reloaded = MedsBoost.load(Path(d) / "model.txt")
    >>> bool(np.allclose(reloaded.predict_proba(X[500:]), p))
    True
    >>> model.num_trees > 0
    True

Models saved under the name medsboost had before MEDS-Tab 0.4.1, sparsegb, still load:

    >>> with tempfile.TemporaryDirectory() as d:
    ...     model.save(Path(d) / "model.txt")
    ...     text = (Path(d) / "model.txt").read_text()
    ...     _ = (Path(d) / "old.txt").write_text(text.replace("medsboost 1", "sparsegb 1", 1))
    ...     old = MedsBoost.load(Path(d) / "old.txt")
    >>> text.startswith("medsboost 1"), bool(np.allclose(old.predict_proba(X[500:]), p))
    (True, True)

Feature importance, like LightGBM's: how often each column is split on, or the total gain of those splits.
The informative columns 0 and 1 come first:

    >>> gain = model.feature_importance("gain")
    >>> splits = model.feature_importance("split")
    >>> gain.shape, splits.dtype, int(splits.sum()) > 0
    ((40,), dtype('int64'), True)
    >>> sorted(np.argsort(-gain)[:2].tolist())
    [0, 1]

Split counts survive any save; gains only a save with ``save_stats`` (format version 2, which predictions
ignore), so a default save is unchanged:

    >>> with tempfile.TemporaryDirectory() as d:
    ...     model.save(Path(d) / "v1.txt")
    ...     model.save(Path(d) / "v2.txt", save_stats=True)
    ...     v1_text = (Path(d) / "v1.txt").read_text()
    ...     v2_text = (Path(d) / "v2.txt").read_text()
    ...     v1 = MedsBoost.load(Path(d) / "v1.txt")
    ...     v2 = MedsBoost.load(Path(d) / "v2.txt")
    >>> v1_text == text, v2_text.startswith("medsboost 2")
    (True, True)
    >>> bool(np.array_equal(v1.feature_importance("split"), splits))
    True
    >>> bool(np.allclose(v2.feature_importance("gain"), gain))
    True
    >>> bool(np.allclose(v2.predict_proba(X[500:]), p))
    True
    >>> v1.feature_importance("gain")
    Traceback (most recent call last):
        ...
    ValueError: this model was loaded from a file saved without node statistics; save it with save_stats=True
    >>> model.feature_importance("cover")
    Traceback (most recent call last):
        ...
    ValueError: importance_type must be one of ['gain', 'split'], got 'cover'

Format version 2 adds, per tree, ``gain hess count`` to each node line (``feature threshold left right``;
a child ``c < 0`` is leaf ``~c``) and, after the leaf values line, a line of leaf hessian sums and a line of
leaf row counts: the node cover that exact TreeSHAP needs, on the tree's (bagged) training rows. Every
node's hessian sum and row count are those of its two children added:

    >>> def stat(nodes, leaves, child, k):  # k: 5 = hessian sum, 6 = row count
    ...     return float(nodes[child][k]) if child >= 0 else leaves[k - 5][~child]
    >>> lines, consistent = v2_text.splitlines(), []
    >>> i = lines.index(f"trees {model.num_trees}") + 1
    >>> while i < len(lines):
    ...     n_nodes, n_leaves = (int(v) for v in lines[i].split()[1:])
    ...     nodes = [line.split() for line in lines[i + 1 : i + 1 + n_nodes]]
    ...     leaves = [[float(v) for v in lines[i + n_nodes + j].split()] for j in (2, 3)]
    ...     consistent += [
    ...         n_leaves == 1
    ...         or all(
    ...             np.isclose(
    ...                 stat(nodes, leaves, int(n[2]), k) + stat(nodes, leaves, int(n[3]), k), float(n[k])
    ...             )
    ...             for n in nodes
    ...             for k in (5, 6)
    ...         )
    ...     ]
    ...     i += n_nodes + 4
    >>> len(consistent) == model.num_trees, all(consistent)
    (True, True)

SHAP values (exact path-dependent TreeSHAP, from the node row counts): for each row, the contributions of the
columns the trees use plus the expected value give the row's log-odds. The informative columns 0 and 1 have
the largest mean absolute values:

    >>> values, columns, expected = model.shap_values(X[500:])
    >>> values.shape == (100, len(columns))
    True
    >>> bool(np.allclose(values.sum(1) + expected, model.predict_raw(X[500:])))
    True
    >>> sorted(columns[np.argsort(-np.abs(values).mean(0))[:2]].tolist())
    [0, 1]
    >>> v2_values, _, v2_expected = v2.shap_values(X[500:])
    >>> bool(np.allclose(v2_values, values)), bool(np.isclose(v2_expected, expected))
    (True, True)
    >>> v1.shap_values(X[500:])
    Traceback (most recent call last):
        ...
    ValueError: this model was loaded from a file saved without node statistics; save it with save_stats=True
"""

from __future__ import annotations

import contextlib
import ctypes as ct
import importlib.util
import json
import logging
import math
import os
from functools import cache
from pathlib import Path

import numpy as np
import scipy.sparse as sp

logger = logging.getLogger(__name__)

NOT_BUILT = (
    "medsboost is not built. The compiled wheels (`pip install meds-tab` on Linux, Windows or Apple-silicon "
    "macOS 15+, Python 3.11-3.13) include it; elsewhere install MEDS-Tab from source with a C++17 compiler "
    "and OpenMP (`pip install --no-binary meds-tab meds-tab`; MSVC on Windows)."
)


def check_inputs(X_train, y_train, X_tuning, y_tuning) -> None:
    """Raises ValueError unless the training and tuning data can be passed to the library.

    The library trusts its inputs: mismatched lengths would make it read past the end of an array, NaN
    values make its sorting undefined, and an empty tuning split gives a model with no trees.

    Examples:
        >>> X = sp.csc_matrix(np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]], dtype=np.float32))
        >>> y = np.array([0, 1, 1])
        >>> check_inputs(X, y, X, y)
        >>> check_inputs(X, y[:2], X, y)
        Traceback (most recent call last):
            ...
        ValueError: y_train has 2 labels for 3 rows of X_train
        >>> check_inputs(X, y, X[:, :1], y)
        Traceback (most recent call last):
            ...
        ValueError: X_tuning has 1 columns, X_train 2
        >>> check_inputs(X, y, X[:0], y[:0])
        Traceback (most recent call last):
            ...
        ValueError: the tuning split is empty; medsboost early-stops on it
        >>> X_nan = X.copy()
        >>> X_nan.data[0] = np.nan
        >>> check_inputs(X_nan, y, X, y)
        Traceback (most recent call last):
            ...
        ValueError: X_train has non-finite values (NaN or inf)
        >>> check_inputs(X, np.array([0, 1, 2]), X, y)
        Traceback (most recent call last):
            ...
        ValueError: y_train must hold binary labels (0/1 or booleans)
    """
    for name, X, y in (("train", X_train, y_train), ("tuning", X_tuning, y_tuning)):
        if X.ndim != 2:
            raise ValueError(f"X_{name} must be 2-dimensional, got shape {X.shape}")
        y = np.asarray(y)
        if y.shape != (X.shape[0],):
            raise ValueError(f"y_{name} has {y.size} labels for {X.shape[0]} rows of X_{name}")
        if X.shape[0] == 0:
            hint = "; medsboost early-stops on it" if name == "tuning" else ""
            raise ValueError(f"the {name} split is empty{hint}")
        values = X.data if sp.issparse(X) else np.asarray(X)
        if not np.isfinite(values).all():
            raise ValueError(f"X_{name} has non-finite values (NaN or inf)")
        if not np.isin(y, (0, 1)).all():
            raise ValueError(f"y_{name} must hold binary labels (0/1 or booleans)")
    if X_tuning.shape[1] != X_train.shape[1]:
        raise ValueError(f"X_tuning has {X_tuning.shape[1]} columns, X_train {X_train.shape[1]}")


I64P, I32P, F32P, F64P = (ct.POINTER(t) for t in (ct.c_int64, ct.c_int32, ct.c_float, ct.c_double))
U8P, U32P = ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_uint32)


def library_path() -> Path:
    spec = importlib.util.find_spec(f"{__package__}._medsboost")
    if spec is None or spec.origin is None:
        raise FileNotFoundError(NOT_BUILT)
    return Path(spec.origin)


def _env_int(name: str) -> int | None:
    with contextlib.suppress(ValueError):
        n = int(os.environ.get(name, "").split(",")[0])  # OMP_NUM_THREADS may list nested levels: "4,2"
        if n > 0:
            return n
    return None


def _cgroup_cpu_quota(
    root: Path = Path("/sys/fs/cgroup"), proc_cgroup: Path = Path("/proc/self/cgroup")
) -> int | None:
    """CPUs allowed by the cgroup CPU quota of this process (containers, Kubernetes, some Slurm setups),
    rounded up; None without a quota. Reads cgroup v2 ``cpu.max`` along the process's cgroup path, else cgroup
    v1 ``cpu.cfs_quota_us`` / ``cpu.cfs_period_us``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     d = Path(d); (d / "job" / "step").mkdir(parents=True)
        ...     _ = (d / "proc").write_text("0::/job/step")
        ...     _ = (d / "cpu.max").write_text("max 100000")
        ...     _ = (d / "job" / "cpu.max").write_text("250000 100000")
        ...     _cgroup_cpu_quota(d, d / "proc")
        3
        >>> _cgroup_cpu_quota(Path("/nonexistent"), Path("/nonexistent/proc")) is None
        True
    """
    limits = []
    with contextlib.suppress(OSError, ValueError):
        rel = ""
        for line in proc_cgroup.read_text().splitlines():
            if line.startswith("0::"):
                rel = line[3:].strip().strip("/")
        d = root / rel if rel else root
        while True:  # the job's cgroup and every parent up to the root
            with contextlib.suppress(OSError, ValueError):
                quota, period = (d / "cpu.max").read_text().split()[:2]
                if quota != "max":
                    limits.append(math.ceil(int(quota) / int(period)))
            if d == root or root not in d.parents:
                break
            d = d.parent
    with contextlib.suppress(OSError, ValueError):
        quota = int((root / "cpu" / "cpu.cfs_quota_us").read_text())
        period = int((root / "cpu" / "cpu.cfs_period_us").read_text())
        if quota > 0 and period > 0:
            limits.append(math.ceil(quota / period))
    return max(1, min(limits)) if limits else None


def _cgroup_memory_limit(
    root: Path = Path("/sys/fs/cgroup"), proc_cgroup: Path = Path("/proc/self/cgroup")
) -> int | None:
    """Bytes allowed by the cgroup memory limit of this process (Slurm jobs, containers), the smallest along
    its cgroup path; None without a limit. Reads cgroup v2 ``memory.max``, else cgroup v1
    ``memory.limit_in_bytes``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     d = Path(d); (d / "job" / "step").mkdir(parents=True)
        ...     _ = (d / "proc").write_text("0::/job/step")
        ...     _ = (d / "memory.max").write_text("max")
        ...     _ = (d / "job" / "memory.max").write_text("8589934592")
        ...     _cgroup_memory_limit(d, d / "proc")
        8589934592
        >>> _cgroup_memory_limit(Path("/nonexistent"), Path("/nonexistent/proc")) is None
        True
    """
    limits = []
    with contextlib.suppress(OSError, ValueError):
        rel = ""
        for line in proc_cgroup.read_text().splitlines():
            if line.startswith("0::"):
                rel = line[3:].strip().strip("/")
        d = root / rel if rel else root
        while True:
            with contextlib.suppress(OSError, ValueError):
                value = (d / "memory.max").read_text().strip()
                if value != "max":
                    limits.append(int(value))
            if d == root or root not in d.parents:
                break
            d = d.parent
    with contextlib.suppress(OSError, ValueError):
        value = int((root / "memory" / "memory.limit_in_bytes").read_text())
        if value < 1 << 60:  # cgroup v1 writes a huge number for "no limit"
            limits.append(value)
    return min(limits) if limits else None


def _meminfo_kb(key: str, path: str = "/proc/meminfo") -> int | None:
    with contextlib.suppress(OSError, ValueError, IndexError):
        for line in Path(path).read_text().splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1])
    return None


def memory_limits() -> dict[str, int]:
    """Every memory limit (bytes) this process can see, by source (sources that do not apply are left out):

    the cgroup limit, Slurm's ``SLURM_MEM_PER_NODE`` (or ``SLURM_MEM_PER_CPU`` x CPUs, both in MB), and the
    machine's ``MemTotal``.
    """
    lim = {}
    if (n := _cgroup_memory_limit()) is not None:
        lim["cgroup"] = n
    if (n := _env_int("SLURM_MEM_PER_NODE")) is not None:
        lim["SLURM_MEM_PER_NODE"] = n << 20
    elif (n := _env_int("SLURM_MEM_PER_CPU")) is not None:
        lim["SLURM_MEM_PER_CPU"] = (n << 20) * (_env_int("SLURM_CPUS_PER_TASK") or 1)
    if (n := _meminfo_kb("MemTotal")) is not None:
        lim["MemTotal"] = n << 10
    return lim


def default_layout_budget() -> int:
    """Bytes the column layouts of a training call may take by default (``layout_memory_gb=None``): half of
    what this process can still allocate, i.e. the smallest of :func:`memory_limits` minus its resident
    memory, and at most the machine's ``MemAvailable``.

    0 (no limit) when no limit is visible.
    """
    lim = memory_limits()
    if not lim:
        return 0
    rss = (_meminfo_kb("VmRSS", "/proc/self/status") or 0) << 10
    free = min(lim.values()) - rss
    if (avail := _meminfo_kb("MemAvailable")) is not None:
        free = min(free, avail << 10)
    return max(1, free // 2)


def thread_limits() -> dict[str, int]:
    """Every CPU limit this process can see, by source (sources that do not apply are left out):

    - ``OMP_NUM_THREADS``: set by the user, by Hydra's joblib launcher (CPU count /
      ``hydra.launcher.n_jobs`` per worker), or by some clusters as a site default;
    - ``SLURM_CPUS_PER_TASK``, else ``SLURM_CPUS_ON_NODE`` divided by ``SLURM_NTASKS_PER_NODE``: the job's
      allocation, even when Slurm does not bind the job to its cores;
    - ``affinity``: the CPUs this process may run on (Slurm core binding, ``taskset``, cpusets);
    - ``cgroup quota``: a CPU quota without a core set (``docker --cpus``, Kubernetes limits);
    - ``cpu_count``: every logical CPU of the machine.
    """
    lim = {}
    if (n := _env_int("OMP_NUM_THREADS")) is not None:
        lim["OMP_NUM_THREADS"] = n
    if (n := _env_int("SLURM_CPUS_PER_TASK")) is not None:
        lim["SLURM_CPUS_PER_TASK"] = n
    elif (n := _env_int("SLURM_CPUS_ON_NODE")) is not None:
        lim["SLURM_CPUS_ON_NODE"] = max(1, n // (_env_int("SLURM_NTASKS_PER_NODE") or 1))
    if hasattr(os, "sched_getaffinity"):
        lim["affinity"] = max(1, len(os.sched_getaffinity(0)))
    if (n := _cgroup_cpu_quota()) is not None:
        lim["cgroup quota"] = n
    lim["cpu_count"] = os.cpu_count() or 1
    return lim


def default_threads() -> int:
    """Threads used for ``threads=0``: the smallest of the CPU limits in :func:`thread_limits`, so a job given
    part of a node never runs more threads than its share (more threads than CPUs only slow training and add
    memory).

    Examples:
        >>> from unittest import mock
        >>> with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "3"}):
        ...     default_threads()
        3
        >>> with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "not a number"}):
        ...     default_threads() >= 1
        True
        >>> env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
        >>> with mock.patch.dict(os.environ, {**env, "SLURM_CPUS_PER_TASK": "2"}, clear=True):
        ...     default_threads() <= 2
        True
    """
    return min(thread_limits().values())


def resolve_threads(threads: int) -> int:
    """``threads``, or :func:`default_threads` for 0; logs the choice and the limits it came from, and warns
    when an explicit count exceeds the CPUs available or when OMP_NUM_THREADS alone holds training far below
    them."""
    lim = thread_limits()
    hw = {k: v for k, v in lim.items() if k != "OMP_NUM_THREADS"}
    available = min(hw.values())
    if threads > 0:
        if threads > available:
            _log_once(
                logging.WARNING,
                f"medsboost: threads={threads} but only {available} CPUs are available ({_fmt(hw)}): "
                "the extra threads slow training down and add memory",
            )
        else:
            _log_once(logging.INFO, f"medsboost: {threads} threads (set explicitly; CPU limits {_fmt(lim)})")
        return threads
    n = min(lim.values())
    source = min(lim, key=lim.get)
    if source == "OMP_NUM_THREADS" and n < available:
        _log_once(
            logging.WARNING,
            f"medsboost: OMP_NUM_THREADS={n} limits training to {n} of the {available} available CPUs "
            f"({_fmt(hw)}); unset it or pass threads to use more",
        )
    else:
        _log_once(logging.INFO, f"medsboost: {n} threads (from {source}; CPU limits {_fmt(lim)})")
    return n


@cache
def _log_once(level: int, message: str) -> None:
    """Logs a thread-count message once per process (every model and matrix resolves its threads)."""
    logger.log(level, message)


def _fmt(lim: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in lim.items())


def is_available() -> bool:
    """Whether the medsboost library is built."""
    try:
        library()
    except (FileNotFoundError, OSError):
        return False
    return True


@cache
def library() -> ct.CDLL:
    lib = ct.CDLL(str(library_path()))
    lib.medsboost_train.restype = ct.c_void_p
    lib.medsboost_train.argtypes = [
        ct.c_int64,
        ct.c_int64,
        I64P,
        I32P,
        F32P,
        F32P,
        ct.c_int64,
        I64P,
        I32P,
        F32P,
        F32P,
        ct.c_int64,
        I64P,
        I32P,
        F32P,
        I32P,
        F64P,
        F64P,
        F64P,
        F64P,
    ]
    lib.medsboost_last_error.restype = ct.c_char_p
    lib.medsboost_last_error.argtypes = []
    lib.medsboost_predict.restype = ct.c_int
    lib.medsboost_predict.argtypes = [ct.c_void_p, ct.c_int64, I64P, I32P, F32P, ct.c_int, F64P]
    lib.medsboost_save.restype = ct.c_int
    lib.medsboost_save.argtypes = [ct.c_void_p, ct.c_char_p]
    lib.medsboost_save_ex.restype = ct.c_int
    lib.medsboost_save_ex.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_int]
    lib.medsboost_feature_importance.restype = ct.c_int
    lib.medsboost_feature_importance.argtypes = [ct.c_void_p, ct.c_int, F64P]
    lib.medsboost_num_used_features.restype = ct.c_int64
    lib.medsboost_num_used_features.argtypes = [ct.c_void_p]
    lib.medsboost_used_features.restype = ct.c_int
    lib.medsboost_used_features.argtypes = [ct.c_void_p, I32P]
    lib.medsboost_shap.restype = ct.c_int
    lib.medsboost_shap.argtypes = [ct.c_void_p, ct.c_int64, I64P, I32P, F32P, ct.c_int, F64P]
    lib.medsboost_load.restype = ct.c_void_p
    lib.medsboost_load.argtypes = [ct.c_char_p]
    lib.medsboost_free.restype = None
    lib.medsboost_free.argtypes = [ct.c_void_p]
    lib.medsboost_num_trees.restype = ct.c_int64
    lib.medsboost_num_trees.argtypes = [ct.c_void_p]
    lib.medsboost_num_features.restype = ct.c_int64
    lib.medsboost_num_features.argtypes = [ct.c_void_p]
    lib.medsboost_binner_new.restype = ct.c_void_p
    lib.medsboost_binner_new.argtypes = [ct.c_int64, ct.c_int, ct.c_int64, ct.c_int]
    lib.medsboost_binner_new_frozen.restype = ct.c_void_p
    lib.medsboost_binner_new_frozen.argtypes = [ct.c_void_p, ct.c_int]
    lib.medsboost_binner_add.restype = ct.c_int
    lib.medsboost_binner_add.argtypes = [ct.c_void_p, ct.c_int64, I64P, I32P, F32P]
    lib.medsboost_binner_finish.restype = ct.c_int
    lib.medsboost_binner_finish.argtypes = [ct.c_void_p]
    lib.medsboost_binner_stats.restype = ct.c_int
    lib.medsboost_binner_stats.argtypes = [ct.c_void_p, F64P]
    lib.medsboost_binner_drop_rare.restype = ct.c_int64
    lib.medsboost_binner_drop_rare.argtypes = [ct.c_void_p, ct.c_int64]
    lib.medsboost_binner_keep.restype = ct.c_int64
    lib.medsboost_binner_keep.argtypes = [ct.c_void_p, U8P]
    lib.medsboost_remap_columns.restype = ct.c_int
    lib.medsboost_remap_columns.argtypes = [ct.c_void_p, ct.c_int64, I32P]
    lib.medsboost_binner_free.restype = None
    lib.medsboost_binner_free.argtypes = [ct.c_void_p]
    lib.medsboost_binner_view.restype = ct.c_int
    lib.medsboost_binner_view.argtypes = [ct.c_void_p, I64P, ct.POINTER(ct.c_void_p)]
    lib.medsboost_binner_bounds.restype = ct.c_int64
    lib.medsboost_binner_bounds.argtypes = [ct.c_void_p]
    lib.medsboost_binner_feats.restype = ct.c_int
    lib.medsboost_binner_feats.argtypes = [ct.c_void_p, I32P, I32P, I64P, F32P]
    lib.medsboost_binner_import.restype = ct.c_void_p
    lib.medsboost_binner_import.argtypes = [
        I64P,
        I64P,
        U8P,
        U8P,
        I64P,
        U32P,
        I32P,
        I32P,
        I64P,
        F32P,
        ct.c_int,
    ]
    lib.medsboost_predict_binned.restype = ct.c_int
    lib.medsboost_predict_binned.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, F64P]
    lib.medsboost_train_binned.restype = ct.c_void_p
    lib.medsboost_train_binned.argtypes = [ct.c_void_p, F32P, ct.c_void_p, F32P, I32P, F64P, F64P, F64P]
    lib.medsboost_train_rows.restype = ct.c_void_p
    lib.medsboost_train_rows.argtypes = [
        ct.c_void_p,
        I64P,
        ct.c_int64,
        F32P,
        I64P,
        ct.c_int64,
        F32P,
        I32P,
        F64P,
        F64P,
        F64P,
    ]
    return lib


def _ptr(a: np.ndarray, t):
    return a.ctypes.data_as(t)


def _csr(X) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    X = sp.csr_matrix(X, dtype=np.float32)
    X.sort_indices()
    return (
        X.indptr.astype(np.int64),
        X.indices.astype(np.int32, copy=False),
        X.data.astype(np.float32),
        X.shape[0],
    )


# Default hyperparameters by training prevalence. Parameters left unset (None) take the "standard" values, or
# the "low_prevalence" ones when the training prevalence is at most LOW_PREVALENCE_MAX (profile="auto").
# The low-prevalence values (kept to 3 significant figures: rounding further cost AUROC) come from a
# multi-objective Optuna search (338 trials, 5 MIMIC-IV tasks at 0.9-71% prevalence), confirmed on held-out
# data the search never saw, 8 unseen NWICU tasks and prevalence ladders down to 0.1%: at <= 3% prevalence,
# AUPRC +6-17% at about the same AUROC (no task more than 0.003 lower). Above 3% they matched the standard
# values but trained about 2x slower, so the standard values stay there.
STANDARD_PROFILE = {
    "max_bin": 15,
    "num_leaves": 127,
    "min_child_samples": 50,
    "lambda_l2": 1.0,
    "learning_rate": 0.05,
    "max_rounds": 1000,
    "min_sum_hessian": 1e-3,
    "layouts": 7,
    "goss_top": 0.3,
    "goss_other": 0.2,
}
LOW_PREVALENCE_PROFILE = {
    "max_bin": 63,
    "num_leaves": 41,
    "min_child_samples": 95,
    "lambda_l2": 0.0211,
    "learning_rate": 0.0202,
    "max_rounds": 2000,
    "min_sum_hessian": 0.00182,
    "layouts": 28,
    "goss_top": 0.186,
    "goss_other": 0.105,
}
LOW_PREVALENCE_MAX = 0.03
PROFILES = ("auto", "standard", "low_prevalence")

# Histogram precision (MedsBoost(precision=...)). Single-precision histograms train ~19% faster with the
# same held-out AUROC on MIMIC-IV tasks of up to ~500k training rows. But a float bin sum stops absorbing
# small hessians once it is large, so its error grows with the rows in the bin, and splits get chosen on
# wrong gains. On synthetic MEDS-like data (dense few-valued columns, 30% prevalence, 500k held-out rows)
# float and double matched at 250k and 1M training rows; at 3M float stopped improving (log-loss 0.4708 vs
# 0.4698 for double) and at 6M it broke down (AUROC 0.806 vs 0.813, log-loss 0.533 vs 0.469, 75 trees vs
# 472). Below that, double gains nothing and costs memory: histogram buffers twice the size (they grow with
# columns x leaves, not rows) plus 8 bytes per training row. On two MIMIC-IV tasks (455k columns, 3 seeds)
# double peaked 0.64 GB higher (2.3 -> 2.9 GB, 2.8 -> 3.4 GB) and was 15-18% slower per tree (1-4% end to
# end), with the same held-out AUROC. "auto" uses double from DOUBLE_PRECISION_MIN_ROWS training rows.
PRECISIONS = ("auto", "float", "double")
DOUBLE_PRECISION_MIN_ROWS = 1_000_000


def _check_goss(goss_top: float, goss_other: float) -> None:
    if not (0 <= goss_top < 1 and 0 <= goss_other <= 1 - goss_top):
        raise ValueError(
            f"Need 0 <= goss_top < 1 and 0 <= goss_other <= 1 - goss_top; got {goss_top}, {goss_other}"
        )
    if goss_top > 0 and goss_other <= 0:
        raise ValueError("goss_other must be > 0 when goss_top > 0 (the rest would never be sampled)")


def _check(lib: ct.CDLL, ok) -> None:
    """Raises the library's last error when a call failed (a null handle or a false status)."""
    if not ok:
        raise RuntimeError(lib.medsboost_last_error().decode())


def _csc_ptrs(ptr: np.ndarray, idx: np.ndarray, val: np.ndarray) -> tuple:
    return _ptr(ptr, I64P), _ptr(idx, I32P), _ptr(val, F32P)


class BinnedMatrix:
    """Rows binned shard by shard for :meth:`MedsBoost.fit_binned`, so the float matrix never exists whole.

    Add row shards in order (any scipy sparse matrix or array, all with ``n_columns`` columns), then call
    :meth:`finish`. A column's bins come from its first ``sample_k`` non-zero values (all of them when it has
    fewer, which then gives the same bins as :meth:`MedsBoost.fit`). Training rows are kept as 1-byte bins
    and delta-coded row indices (~2-3 bytes per non-zero instead of 8). Evaluation rows use
    :meth:`frozen` (the training bins). :meth:`MedsBoost.fit_binned` takes over both matrices' data.

    Examples:
        >>> X = sp.random(600, 40, density=0.3, format="csr", random_state=0, dtype=np.float32)
        >>> y = (X[:, 0].toarray().ravel() + X[:, 1].toarray().ravel() > 0.6).astype(np.float32)
        >>> tr = BinnedMatrix(40, max_bin=15, threads=2)
        >>> for a in range(0, 400, 150):
        ...     tr.add(X[a : min(a + 150, 400)])
        >>> tr.finish()
        >>> tu = BinnedMatrix.frozen(tr)
        >>> tu.add(X[400:500])
        >>> tu.finish()
        >>> kw = dict(threads=2, num_leaves=15, min_child_samples=5, max_rounds=40, early_stopping=10)
        >>> m1 = MedsBoost(**kw).fit_binned(tr, y[:400], tu, y[400:500])
        >>> m2 = MedsBoost(**kw).fit(X[:400], y[:400], X[400:500], y[400:500])
        >>> bool(np.array_equal(m1.predict_raw(X[500:]), m2.predict_raw(X[500:])))
        True
    """

    def __init__(
        self,
        n_columns: int,
        max_bin: int = 15,
        sample_k: int = 4096,
        threads: int = 0,
        *,
        frozen_from: BinnedMatrix | None = None,
    ):
        self._handle = None
        self.finished = self.consumed = False
        self.frozen_from = frozen_from
        lib = library()
        if frozen_from is None:
            self.n_columns, self.max_bin, self.sample_k = int(n_columns), int(max_bin), int(sample_k)
            self.threads = resolve_threads(int(threads or 0))
            self._handle = lib.medsboost_binner_new(self.n_columns, self.max_bin, self.sample_k, self.threads)
        else:
            if not frozen_from.finished or frozen_from.frozen_from is not None:
                raise ValueError("frozen() needs a finished training BinnedMatrix")
            self.n_columns, self.max_bin = frozen_from.n_columns, frozen_from.max_bin
            self.sample_k = frozen_from.sample_k
            self.threads = int(threads) or frozen_from.threads
            self._handle = lib.medsboost_binner_new_frozen(frozen_from._handle, self.threads)
        _check(lib, self._handle)

    @classmethod
    def frozen(cls, train: BinnedMatrix, threads: int = 0) -> BinnedMatrix:
        """An evaluation matrix binned with the bins of a finished training matrix."""
        return cls(train.n_columns, threads=threads, frozen_from=train)

    def add(self, X) -> None:
        """Appends a shard of rows (after every row added so far)."""
        if self.finished:
            raise RuntimeError("add() after finish()")
        X = sp.csc_matrix(X, dtype=np.float32)
        if X.shape[1] != self.n_columns:
            raise ValueError(f"the shard has {X.shape[1]} columns, expected {self.n_columns}")
        X.sort_indices()
        ptr, idx = X.indptr.astype(np.int64), X.indices.astype(np.int32, copy=False)
        val = np.ascontiguousarray(X.data, dtype=np.float32)
        lib = library()
        _check(lib, lib.medsboost_binner_add(self._handle, X.shape[0], *_csc_ptrs(ptr, idx, val)) == 0)

    def finish(self) -> None:
        """Ends the matrix: no more rows can be added."""
        lib = library()
        _check(lib, lib.medsboost_binner_finish(self._handle) == 0)
        self.finished = True

    # Arrays of a saved matrix: name, dtype, index of its size in the view's sizes (None: m + 1).
    _ARRAYS = (
        ("ptr", np.int64, None),
        ("bin", np.uint8, 6),
        ("bytes", np.uint8, 7),
        ("bpos", np.int64, 8),
        ("brow", np.uint32, 8),
    )
    _FORMAT = 1

    def _feats(self) -> dict[str, np.ndarray]:
        """The bins of every column (count, zero bin, upper bounds), as flat arrays."""
        lib = library()
        m, bounds = self.n_columns, int(lib.medsboost_binner_bounds(self._handle))
        f = {
            "nbin": np.zeros(m, np.int32),
            "zero_bin": np.zeros(m, np.int32),
            "ub_off": np.zeros(m + 1, np.int64),
            "ub": np.zeros(max(bounds, 1), np.float32),
        }
        status = lib.medsboost_binner_feats(
            self._handle,
            _ptr(f["nbin"], I32P),
            _ptr(f["zero_bin"], I32P),
            _ptr(f["ub_off"], I64P),
            _ptr(f["ub"], F32P),
        )
        _check(lib, status == 0)
        f["ub"] = f["ub"][:bounds]
        return f

    def save(self, path) -> None:
        """Writes a finished matrix to the directory ``path`` (created), for :meth:`load`: a hyperparameter
        sweep can then bin its data once. Not after :meth:`MedsBoost.fit_binned`, which takes the data over.

        Examples:
            >>> import tempfile
            >>> X = sp.random(300, 20, density=0.3, format="csr", random_state=0, dtype=np.float32)
            >>> tr = BinnedMatrix(20, max_bin=15, threads=2)
            >>> tr.add(X[:200])
            >>> tr.finish()
            >>> with tempfile.TemporaryDirectory() as d:
            ...     tr.save(d)
            ...     back = BinnedMatrix.load(d, threads=2)
            ...     same = all(np.array_equal(a, b) for a, b in zip(tr._arrays(), back._arrays()))
            >>> same, back.stats["rows"], back.max_bin
            (True, 200, 15)
        """
        if not self.finished or self.consumed:
            raise ValueError("save() needs a finished BinnedMatrix that fit_binned has not taken over")
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        sizes, arrays = self._view()
        for (name, _, _), a in zip(self._ARRAYS, arrays, strict=True):
            np.save(out / f"{name}.npy", a)
        for name, a in self._feats().items():
            np.save(out / f"{name}.npy", a)
        meta = {"format": self._FORMAT, "sizes": [int(v) for v in sizes], "sample_k": self.sample_k}
        (out / "meta.json").write_text(json.dumps(meta))

    def _view(self) -> tuple[np.ndarray, list[np.ndarray]]:
        """The sizes and the store's arrays (views of the library's memory, valid while it is unchanged)."""
        lib = library()
        sizes = np.zeros(10, np.int64)
        ptrs = (ct.c_void_p * 5)()
        _check(lib, lib.medsboost_binner_view(self._handle, _ptr(sizes, I64P), ptrs) == 0)
        arrays = []
        for (_, dtype, k), p in zip(self._ARRAYS, ptrs, strict=True):
            n = int(sizes[0]) + 1 if k is None else int(sizes[k])
            if n == 0 or not p:
                arrays.append(np.zeros(0, dtype))
                continue
            c_type = np.ctypeslib.as_ctypes_type(np.dtype(dtype))
            arrays.append(np.ctypeslib.as_array(ct.cast(p, ct.POINTER(c_type)), shape=(n,)))
        return sizes, arrays

    def _arrays(self) -> list[np.ndarray]:
        """Copies of the store's arrays and bins (for tests)."""
        _, arrays = self._view()
        return [a.copy() for a in arrays] + list(self._feats().values())

    @classmethod
    def load(cls, path, threads: int = 0, frozen_from: BinnedMatrix | None = None) -> BinnedMatrix:
        """A finished matrix written by :meth:`save`.

        An evaluation matrix (:meth:`frozen`) needs the training
        matrix it was binned with, whose bins it must have.
        """
        src = Path(path)
        meta = json.loads((src / "meta.json").read_text())
        if meta.get("format") != cls._FORMAT:
            raise ValueError(f"{src}: binned matrix format {meta.get('format')}, expected {cls._FORMAT}")
        sizes = np.asarray(meta["sizes"], dtype=np.int64)
        frozen = bool(sizes[5])
        if frozen != (frozen_from is not None):
            raise ValueError(f"{src}: an evaluation matrix loads with frozen_from, a training one without")
        arrays = [np.load(src / f"{name}.npy", mmap_mode="r") for name, _, _ in cls._ARRAYS]
        feats = {k: np.load(src / f"{k}.npy") for k in ("nbin", "zero_bin", "ub_off", "ub")}
        m = int(sizes[0])
        expected = [m + 1 if k is None else int(sizes[k]) for _, _, k in cls._ARRAYS]
        for (name, dtype, _), a, n in zip(cls._ARRAYS, arrays, expected, strict=True):
            if a.dtype != dtype or a.shape != (n,):
                raise ValueError(f"{src}: {name}.npy is {a.dtype}{a.shape}, expected {np.dtype(dtype)}({n},)")
        if frozen_from is not None:
            train = frozen_from._feats()
            if any(not np.array_equal(train[k], feats[k]) for k in train):
                raise ValueError(f"{src}: its bins are not those of the given training matrix")
        out = cls.__new__(cls)
        out._handle = None
        out.finished, out.consumed, out.frozen_from = True, False, frozen_from
        out.n_columns, out.max_bin, out.sample_k = m, int(sizes[4]), int(meta.get("sample_k", sizes[3]))
        out.threads = (
            (int(threads) or frozen_from.threads) if frozen_from else resolve_threads(int(threads or 0))
        )

        def ptr(a, t):
            a = np.ascontiguousarray(a) if len(a) else np.zeros(1, a.dtype)
            return a, ct.cast(a.ctypes.data, t)

        keep = [ptr(a, t) for a, t in zip(arrays, (I64P, U8P, U8P, I64P, U32P), strict=True)]
        fk = [
            ptr(feats[k], t) for k, t in (("nbin", I32P), ("zero_bin", I32P), ("ub_off", I64P), ("ub", F32P))
        ]
        lib = library()
        out._handle = lib.medsboost_binner_import(
            _ptr(sizes, I64P), *(p for _, p in keep), *(p for _, p in fk), out.threads
        )
        del keep, fk, arrays
        _check(lib, out._handle)
        return out

    @property
    def stats(self) -> dict:
        """Rows, stored entries, store size, time spent and the columns binned from a sample."""
        out = np.zeros(7)
        library().medsboost_binner_stats(self._handle, _ptr(out, F64P))
        keys = ("rows", "entries", "store_bytes", "add_s", "finish_s", "input_nnz", "sampled_columns")
        return {k: (float(v) if k.endswith("_s") else int(v)) for k, v in zip(keys, out, strict=True)}

    def drop_rare(self, min_nnz: int) -> int:
        """Makes the columns with fewer than ``min_nnz`` non-zero rows unusable (before :meth:`frozen`, which
        copies the bins); returns the number of usable columns."""
        if not self.finished or self.frozen_from is not None:
            raise ValueError("drop_rare needs a finished training BinnedMatrix")
        return int(library().medsboost_binner_drop_rare(self._handle, int(min_nnz)))

    def keep_columns(self, keep: np.ndarray) -> int:
        """Makes the columns where ``keep`` is False unusable, as :meth:`drop_rare`."""
        if not self.finished or self.frozen_from is not None:
            raise ValueError("keep_columns needs a finished training BinnedMatrix")
        keep = np.ascontiguousarray(keep, dtype=np.uint8)
        return int(library().medsboost_binner_keep(self._handle, _ptr(keep, U8P)))

    @property
    def n_rows(self) -> int:
        return self.stats["rows"]

    def free(self) -> None:
        if getattr(self, "_handle", None):
            with contextlib.suppress(Exception):
                library().medsboost_binner_free(self._handle)
            self._handle = None

    def __del__(self):
        self.free()


class MedsBoost:
    """Binary gradient-boosted trees; see the module docstring.

    Hyperparameters left as None follow ``profile``: ``"auto"`` (the default) uses ``STANDARD_PROFILE``, or
    ``LOW_PREVALENCE_PROFILE`` when the training prevalence is at most ``LOW_PREVALENCE_MAX`` (3%);
    ``"standard"`` and ``"low_prevalence"`` force one. Explicitly given values always win. ``params`` shows
    standard values until ``fit`` resolves the profile; ``info["profile"]`` records the one used.

    Args:
        threads: worker threads (0: ``OMP_NUM_THREADS`` if set, else every available CPU).
        max_bin: bins per feature (zero has its own bin), at most 255.
        num_leaves: leaves per tree (leaf-wise growth).
        min_child_samples: minimum rows in each child of a split.
        lambda_l2: L2 penalty on leaf values.
        learning_rate: shrinkage.
        bagging_fraction: rows sampled (without replacement) per tree; used only when GOSS is off
            (``goss_top=0``).
        max_rounds: maximum number of trees.
        early_stopping: stop after this many trees without a better tuning log-loss; the best tree count is
            kept.
        seed: random seed (bagging and column sampling).
        min_sum_hessian: minimum hessian sum in each child.
        layouts: number of precomputed column layouts (multiple of 7); 0 draws a fresh column sample every
            `refresh` trees instead. Only matters when slots are given.
        layout_memory_gb: memory (GB) the built layouts may hold together. A layout is a row-major copy of
            its columns (about a fifth of the training data each with MEDS-Tab's windows), built when a tree
            first draws it; past this budget the least recently used ones are freed and rebuilt when drawn
            again. The layouts and draws are the same, so the model is too: only training time changes.
            None: half of the memory still available when training starts (:func:`default_layout_budget`);
            0: no limit (every layout stays built).
        refresh: trees per column sample (or per layout draw).
        slot_k: columns of each slot a sample uses (``layouts=0`` only); 1 = one window per (code,
            aggregation).
        goss_top: gradient-based one-side sampling (GOSS, as in LightGBM): each tree keeps the ``goss_top``
            share of rows with the largest |gradient| ...
        goss_other: ... plus a random ``goss_other`` share of the rest, up-weighted by
            ``(1 - goss_top) / goss_other``. ``goss_top=0`` uses plain bagging (``bagging_fraction``)
            instead. With single-precision histograms, the default 0.3 / 0.2 (half the rows per tree) trained
            22% faster in total than double-precision bagging 0.8 on 10 MIMIC-IV tasks, with the same held-out
            AUROC.
        profile: ``"auto"``, ``"standard"`` or ``"low_prevalence"`` (see above).
        save_stats: also write node statistics when saving (format version 2): each split's gain, and the
            hessian sum and row count (cover) of every node and leaf. Then ``feature_importance("gain")``
            works on the reloaded model, and the file has what exact TreeSHAP needs. Off by default: the
            saved file is then the version 1 format that every MEDS-Tab release reads. Does not affect
            training.
        precision: histogram precision: ``"float"``, ``"double"``, or ``"auto"`` (the default): double
            from ``DOUBLE_PRECISION_MIN_ROWS`` (1M) training rows, float below. ``info["precision"]``
            records the one used.
    """

    def __init__(
        self,
        threads: int = 0,
        max_bin: int | None = None,
        num_leaves: int | None = None,
        min_child_samples: int | None = None,
        lambda_l2: float | None = None,
        learning_rate: float | None = None,
        bagging_fraction: float = 0.8,
        max_rounds: int | None = None,
        early_stopping: int = 20,
        seed: int = 1,
        min_sum_hessian: float | None = None,
        layouts: int | None = None,
        layout_memory_gb: float | None = None,
        refresh: int = 1,
        save_stats: bool = False,
        slot_k: int = 1,
        goss_top: float | None = None,
        goss_other: float | None = None,
        profile: str = "auto",
        precision: str = "auto",
    ):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
        given = {
            "max_bin": max_bin,
            "num_leaves": num_leaves,
            "min_child_samples": min_child_samples,
            "lambda_l2": lambda_l2,
            "learning_rate": learning_rate,
            "max_rounds": max_rounds,
            "min_sum_hessian": min_sum_hessian,
            "layouts": layouts,
            "goss_top": goss_top,
            "goss_other": goss_other,
        }
        self.profile = profile
        self.precision = precision
        self._explicit = {k: v for k, v in given.items() if v is not None}
        resolved = {**self._profile_values("low_prevalence" if profile == "low_prevalence" else "standard")}
        for name in ("standard", "low_prevalence"):  # every combination a fit may use must be valid
            if profile in ("auto", name):
                values = self._profile_values(name)
                _check_goss(values["goss_top"], values["goss_other"])
        self.params = {
            "threads": resolve_threads(int(threads or 0)),
            **{
                k: resolved[k]
                for k in ("max_bin", "num_leaves", "min_child_samples", "lambda_l2", "learning_rate")
            },
            "bagging_fraction": bagging_fraction,
            "max_rounds": resolved["max_rounds"],
            "early_stopping": early_stopping,
            "seed": seed,
            "min_sum_hessian": resolved["min_sum_hessian"],
            "layouts": resolved["layouts"],
            "refresh": refresh,
            "slot_k": slot_k,
            "goss_top": resolved["goss_top"],
            "goss_other": resolved["goss_other"],
            "precision": precision,  # "float" or "double" once fit resolves "auto"
        }
        self.save_stats = bool(save_stats)  # an output option, not a training parameter
        if layout_memory_gb is not None and layout_memory_gb < 0:
            raise ValueError(f"layout_memory_gb must be >= 0 or None, got {layout_memory_gb}")
        self.layout_memory_gb = layout_memory_gb  # a memory limit: does not change the model
        self._handle = None
        self.info: dict = {}

    def _profile_values(self, name: str) -> dict:
        """The profile's values, overridden by the explicitly given ones."""
        base = LOW_PREVALENCE_PROFILE if name == "low_prevalence" else STANDARD_PROFILE
        return {**base, **self._explicit}

    def _profile_name(self, prevalence: float) -> str:
        if self.profile == "auto":
            return "low_prevalence" if prevalence <= LOW_PREVALENCE_MAX else "standard"
        return self.profile

    def _resolve_profile(self, prevalence: float, n_rows: int) -> str:
        """Sets the profile-dependent params for training data of this prevalence, and the histogram precision
        for this many training rows; returns the profile used."""
        name = self._profile_name(prevalence)
        self.params.update(self._profile_values(name))
        precision = self.precision
        if precision == "auto":
            precision = "double" if n_rows >= DOUBLE_PRECISION_MIN_ROWS else "float"
        self.params["precision"] = precision
        return name

    def _info(self, info: np.ndarray, profile: str, prevalence: float) -> dict:
        """The training call's info array as a dict."""
        return {
            "profile": profile,
            "prevalence": prevalence,
            "precision": self.params["precision"],
            "best_iteration": int(info[0]),
            "trees_trained": int(info[1]),
            "binning_s": float(info[2]),
            "boosting_s": float(info[4]),
            # Phase timers of the C++ trainer, in seconds, for profiling: binning the tuning/held-out rows,
            # building column layouts, growing trees (of which root histograms, partitioning and the
            # histogram passes of splits) and updating scores.
            "eval_binning_s": float(info[3]),
            "subset_s": float(info[5]),
            "grow_s": float(info[6]),
            "root_s": float(info[9]),
            "partition_s": float(info[10]),
            "split_hist_s": float(info[11] + info[12]),
            "score_s": float(info[7]),
            # Layouts built (more than `layouts` when the memory budget freed and rebuilt some).
            "layout_builds": int(info[15]),
        }

    def _layout_budget(self) -> float:
        """Bytes the built layouts may take (0: no limit), resolved when a training call starts."""
        gb = getattr(self, "layout_memory_gb", None)
        return float(default_layout_budget()) if gb is None else float(gb) * 2**30

    def _param_array(self) -> np.ndarray:
        p = self.params
        return np.array(
            [
                p["threads"],
                p["max_bin"],
                p["num_leaves"],
                p["min_child_samples"],
                p["lambda_l2"],
                p["learning_rate"],
                p["bagging_fraction"],
                p["max_rounds"],
                p["early_stopping"],
                p["seed"],
                p["min_sum_hessian"],
                p["slot_k"],
                p["refresh"],
                self._layout_budget(),
                p["layouts"],
                p["goss_top"],  # GOSS top share (0: bagging)
                p["goss_other"],  # GOSS other share
                p["precision"] == "double",  # histogram precision (resolved by _resolve_profile)
            ],
            dtype=np.float64,
        )

    def fit(self, X_train, y_train, X_tuning, y_tuning, slots: np.ndarray | None = None) -> MedsBoost:
        """Trains on (X_train, y_train) with early stopping on (X_tuning, y_tuning).

        Args:
            slots: int array, one per column: columns sharing a slot are alternatives (one is used per
                tree); -1 means always used. None: every column in its own slot (no column sampling).
        """
        check_inputs(X_train, y_train, X_tuning, y_tuning)
        lib = library()
        X = sp.csc_matrix(X_train, dtype=np.float32)
        X.sort_indices()
        n, m = X.shape
        cptr, cidx, cval = X.indptr.astype(np.int64), X.indices.astype(np.int32, copy=False), X.data
        y = np.ascontiguousarray(y_train, dtype=np.float32)
        prevalence = float(y.mean()) if len(y) else 0.0
        profile = self._resolve_profile(prevalence, n)
        tptr, tidx, tval, n_tun = _csr(X_tuning)
        yt = np.ascontiguousarray(y_tuning, dtype=np.float32)
        slots = np.arange(m, dtype=np.int32) if slots is None else np.ascontiguousarray(slots, dtype=np.int32)
        if slots.shape != (m,):
            raise ValueError(f"slots must have one entry per column ({m}), got {slots.shape}")
        empty_i64, empty_i32, empty_f32 = (
            np.zeros(1, np.int64),
            np.zeros(1, np.int32),
            np.zeros(1, np.float32),
        )
        out_tun, out_held, info = np.zeros(max(n_tun, 1)), np.zeros(1), np.zeros(16)
        self.free()
        self._handle = lib.medsboost_train(
            n,
            m,
            _ptr(cptr, I64P),
            _ptr(cidx, I32P),
            _ptr(cval, F32P),
            _ptr(y, F32P),
            n_tun,
            _ptr(tptr, I64P),
            _ptr(tidx, I32P),
            _ptr(tval, F32P),
            _ptr(yt, F32P),
            0,
            _ptr(empty_i64, I64P),
            _ptr(empty_i32, I32P),
            _ptr(empty_f32, F32P),
            _ptr(slots, I32P),
            _ptr(self._param_array(), F64P),
            _ptr(out_tun, F64P),
            _ptr(out_held, F64P),
            _ptr(info, F64P),
        )
        if not self._handle:  # null: training failed; the library kept the reason
            self._handle = None
            raise RuntimeError(f"medsboost training failed: {lib.medsboost_last_error().decode()}")
        self.info = self._info(info, profile, prevalence)
        return self

    def fit_binned(
        self,
        train: BinnedMatrix,
        y_train,
        tuning: BinnedMatrix,
        y_tuning,
        slots: np.ndarray | None = None,
    ) -> MedsBoost:
        """:meth:`fit` from :class:`BinnedMatrix` inputs (the tuning one :meth:`BinnedMatrix.frozen` from the
        training one). Takes over both matrices' data; they cannot be reused.

        The matrices' ``max_bin`` must be the profile's (:meth:`binning_params` gives it for a prevalence).
        """
        if not (train.finished and tuning.finished) or tuning.frozen_from is not train:
            raise ValueError("fit_binned needs a finished training BinnedMatrix and a finished frozen() one")
        if train.consumed or tuning.consumed:
            raise ValueError("these BinnedMatrix objects were already used by fit_binned")
        y = np.ascontiguousarray(y_train, dtype=np.float32)
        yt = np.ascontiguousarray(y_tuning, dtype=np.float32)
        if len(y) != train.n_rows or len(yt) != tuning.n_rows:
            raise ValueError(f"labels: {len(y)} / {len(yt)} for {train.n_rows} / {tuning.n_rows} rows")
        profile, prevalence, slots = self._binned_setup(train, y, yt, slots)
        out_tun, info = np.zeros(len(yt)), np.zeros(16)
        self.free()
        self._handle = library().medsboost_train_binned(
            train._handle,
            _ptr(y, F32P),
            tuning._handle,
            _ptr(yt, F32P),
            _ptr(slots, I32P),
            _ptr(self._param_array(), F64P),
            _ptr(out_tun, F64P),
            _ptr(info, F64P),
        )
        train.consumed = tuning.consumed = True
        return self._binned_done(out_tun, info, profile, prevalence)

    def fit_binned_rows(
        self, train: BinnedMatrix, y, fit_rows, stop_rows, slots: np.ndarray | None = None
    ) -> MedsBoost:
        """:meth:`fit` on some rows of a training :class:`BinnedMatrix`, which stays usable (the members of an
        ensemble share it): trains on ``fit_rows`` and early-stops on ``stop_rows`` (disjoint row indices;
        ``y`` has one label per row of the matrix). Costs one compact copy of the fit rows while training.

        With few distinct values per column (each its own bin, whichever rows the bins come from), this is
        :meth:`fit` on those rows:

        Examples:
            >>> X = sp.random(600, 40, density=0.3, format="csr", random_state=0, dtype=np.float32)
            >>> X.data = np.ceil(X.data * 6)
            >>> y = (X[:, 0].toarray().ravel() + X[:, 1].toarray().ravel() > 4).astype(np.float32)
            >>> tr = BinnedMatrix(40, max_bin=15, threads=2)
            >>> tr.add(X[:500])
            >>> tr.finish()
            >>> kw = dict(threads=2, num_leaves=15, min_child_samples=5, max_rounds=40, early_stopping=10)
            >>> stop_rows = np.arange(0, 500, 5)
            >>> fit_rows = np.setdiff1d(np.arange(500), stop_rows)
            >>> m1 = MedsBoost(**kw).fit_binned_rows(tr, y[:500], fit_rows, stop_rows)
            >>> m2 = MedsBoost(**kw).fit(X[fit_rows], y[fit_rows], X[stop_rows], y[stop_rows])
            >>> bool(np.array_equal(m1.predict_raw(X[500:]), m2.predict_raw(X[500:])))
            True
            >>> m3 = MedsBoost(**kw).fit_binned_rows(tr, y[:500], fit_rows, stop_rows)  # reusable
            >>> bool(np.array_equal(m1.predict_raw(X[500:]), m3.predict_raw(X[500:])))
            True
        """
        if not train.finished or train.frozen_from is not None or train.consumed:
            raise ValueError("fit_binned_rows needs a finished training BinnedMatrix not given to fit_binned")
        y = np.asarray(y, dtype=np.float32)
        if len(y) != train.n_rows:
            raise ValueError(f"labels: {len(y)} for {train.n_rows} rows")
        fit_rows = np.ascontiguousarray(fit_rows, dtype=np.int64)
        stop_rows = np.ascontiguousarray(stop_rows, dtype=np.int64)
        for rows in (fit_rows, stop_rows):
            if len(rows) and (rows[0] < 0 or rows[-1] >= len(y) or np.any(np.diff(rows) <= 0)):
                raise ValueError("fit_rows and stop_rows must be ascending, distinct and in range")
        if np.intersect1d(fit_rows, stop_rows, assume_unique=True).size:
            raise ValueError("fit_rows and stop_rows must be disjoint")
        y_fit = np.ascontiguousarray(y[fit_rows])
        y_stop = np.ascontiguousarray(y[stop_rows])
        profile, prevalence, slots = self._binned_setup(train, y_fit, y_stop, slots)
        out_stop, info = np.zeros(len(stop_rows)), np.zeros(16)
        self.free()
        self._handle = library().medsboost_train_rows(
            train._handle,
            _ptr(fit_rows, I64P),
            len(fit_rows),
            _ptr(y_fit, F32P),
            _ptr(stop_rows, I64P),
            len(stop_rows),
            _ptr(y_stop, F32P),
            _ptr(slots, I32P),
            _ptr(self._param_array(), F64P),
            _ptr(out_stop, F64P),
            _ptr(info, F64P),
        )
        return self._binned_done(out_stop, info, profile, prevalence)

    def _binned_setup(self, train: BinnedMatrix, y_fit, y_stop, slots) -> tuple[str, float, np.ndarray]:
        """Resolves the profile for these training labels and checks it against the matrix's bins; returns
        (profile, prevalence, slots as int32)."""
        if len(y_stop) == 0:
            raise ValueError("the early-stopping rows are empty")
        prevalence = float(np.mean(y_fit)) if len(y_fit) else 0.0
        profile = self._resolve_profile(prevalence, len(y_fit))
        if int(self.params["max_bin"]) != train.max_bin:
            raise ValueError(
                f"the matrix was binned with max_bin={train.max_bin}, the {profile} profile uses "
                f"{self.params['max_bin']}: build it with MedsBoost.binning_params(prevalence)"
            )
        m = train.n_columns
        slots = np.arange(m, dtype=np.int32) if slots is None else np.ascontiguousarray(slots, dtype=np.int32)
        if slots.shape != (m,):
            raise ValueError(f"slots must have one entry per column ({m}), got {slots.shape}")
        return profile, prevalence, slots

    def _binned_done(
        self, out_stop: np.ndarray, info: np.ndarray, profile: str, prevalence: float
    ) -> MedsBoost:
        if not self._handle:
            self._handle = None
            raise RuntimeError(f"medsboost training failed: {library().medsboost_last_error().decode()}")
        # Raw scores of the early-stopping rows at the kept tree count (saves reading them again).
        self.tuning_raw = out_stop
        self.info = self._info(info, profile, prevalence)
        return self

    def binning_params(self, prevalence: float) -> dict:
        """``max_bin`` and ``threads`` of the :class:`BinnedMatrix` for training data of this prevalence."""
        max_bin = self._profile_values(self._profile_name(prevalence))["max_bin"]
        return {"max_bin": int(max_bin), "threads": int(self.params["threads"])}

    def predict_raw(self, X) -> np.ndarray:
        """Log-odds for each row of X (same column layout as training)."""
        if self._handle is None:
            raise RuntimeError("model is not trained or loaded")
        lib = library()
        ptr, idx, val, n = _csr(X)
        if X.shape[1] != lib.medsboost_num_features(self._handle):
            raise ValueError(
                f"X has {X.shape[1]} columns, the model {lib.medsboost_num_features(self._handle)}"
            )
        out = np.zeros(n)
        lib.medsboost_predict(
            self._handle,
            n,
            _ptr(ptr, I64P),
            _ptr(idx, I32P),
            _ptr(val, F32P),
            int(self.params["threads"]),
            _ptr(out, F64P),
        )
        return out

    def predict_proba(self, X) -> np.ndarray:
        """Probability of the positive class for each row of X."""
        return 1.0 / (1.0 + np.exp(-self.predict_raw(X)))

    def predict_raw_binned(self, rows: BinnedMatrix) -> np.ndarray:
        """Log-odds for each row of a finished :meth:`BinnedMatrix.frozen` matrix binned with this model's
        training bins: the same scores as :meth:`predict_raw` on those rows, without the float values.

        Examples:
            >>> X = sp.random(600, 40, density=0.3, format="csr", random_state=0, dtype=np.float32)
            >>> y = (X[:, 0].toarray().ravel() + X[:, 1].toarray().ravel() > 0.6).astype(np.float32)
            >>> tr = BinnedMatrix(40, max_bin=15, threads=2)
            >>> tr.add(X[:400])
            >>> tr.finish()
            >>> tu, ho = BinnedMatrix.frozen(tr), BinnedMatrix.frozen(tr)
            >>> tu.add(X[400:500])
            >>> tu.finish()
            >>> ho.add(X[500:])
            >>> ho.finish()
            >>> kw = dict(threads=2, num_leaves=15, min_child_samples=5, max_rounds=40, early_stopping=10)
            >>> m = MedsBoost(**kw).fit_binned(tr, y[:400], tu, y[400:500])
            >>> bool(np.allclose(m.predict_raw_binned(ho), m.predict_raw(X[500:]), rtol=0, atol=1e-12))
            True
        """
        if self._handle is None:
            raise RuntimeError("model is not trained or loaded")
        if not rows.finished or rows.frozen_from is None:
            raise ValueError("predict_raw_binned needs a finished frozen() BinnedMatrix")
        lib = library()
        out = np.zeros(rows.n_rows)
        status = lib.medsboost_predict_binned(
            self._handle, rows._handle, int(self.params["threads"]), _ptr(out, F64P)
        )
        _check(lib, status == 0)
        return out

    def predict_proba_binned(self, rows: BinnedMatrix) -> np.ndarray:
        """Probability of the positive class for each row of a frozen :class:`BinnedMatrix`."""
        return 1.0 / (1.0 + np.exp(-self.predict_raw_binned(rows)))

    @property
    def num_trees(self) -> int:
        return int(library().medsboost_num_trees(self._handle)) if self._handle is not None else 0

    def keep_columns(self, keep: np.ndarray) -> None:
        """Renumbers the model's columns to those where ``keep`` is True."""
        keep = np.asarray(keep, dtype=bool)
        lib = library()
        new_of_old = np.where(keep, np.cumsum(keep) - 1, -1).astype(np.int32)
        if lib.medsboost_remap_columns(self._handle, int(keep.sum()), _ptr(new_of_old, I32P)) != 0:
            raise ValueError("the model splits on a column outside keep")

    def save(self, path, save_stats: bool | None = None) -> None:
        """Writes the model in medsboost's text format.

        Args:
            save_stats: write node statistics: split gains and node / leaf cover (format version 2); None uses
                the ``save_stats`` the model was created with.

        Raises:
            ValueError: statistics were requested for a model loaded from a file saved without them.
            OSError: the file could not be written.
        """
        if self._handle is None:
            raise OSError(f"could not save the model to {path}: it is not trained or loaded")
        stats = self.save_stats if save_stats is None else bool(save_stats)
        status = library().medsboost_save_ex(self._handle, str(path).encode(), int(stats))
        if status == 2:
            raise ValueError("this model was loaded from a file saved without node statistics")
        if status != 0:
            raise OSError(f"could not save the model to {path}")

    def feature_importance(self, importance_type: str = "split") -> np.ndarray:
        """Importance of each column, like LightGBM's ``Booster.feature_importance``.

        Args:
            importance_type: "split" (int array: how many splits use the column) or "gain" (float array: the
                total gain of those splits).

        Raises:
            ValueError: an unknown importance type, or "gain" for a model loaded from a file saved without
                node statistics (see ``save_stats``).
        """
        kinds = {"split": 0, "gain": 1}
        if importance_type not in kinds:
            raise ValueError(f"importance_type must be one of {sorted(kinds)}, got {importance_type!r}")
        if self._handle is None:
            raise RuntimeError("model is not trained or loaded")
        lib = library()
        out = np.zeros(int(lib.medsboost_num_features(self._handle)))
        status = lib.medsboost_feature_importance(self._handle, kinds[importance_type], _ptr(out, F64P))
        if status == 2:
            raise ValueError(
                "this model was loaded from a file saved without node statistics; "
                "save it with save_stats=True"
            )
        return out.astype(np.int64) if importance_type == "split" else out

    def shap_values(self, X) -> tuple[np.ndarray, np.ndarray, float]:
        """Exact SHAP values of each row of X (same column layout as training), in log-odds.

        Path-dependent TreeSHAP (Lundberg, Erion and Lee, 2018), like ``shap.TreeExplainer`` with
        ``feature_perturbation="tree_path_dependent"`` and LightGBM's ``pred_contrib``: a feature's value is
        averaged out over the training rows that reach each node (the node row counts saved with
        ``save_stats``). Each row's values and the expected value add up to ``predict_raw``.

        Only the columns the trees split on can have a non-zero value, so only those are returned: on wide
        tabularized data they are a small part of the columns.

        Returns:
            values: (rows, k) contributions of the k used columns.
            columns: (k,) their column indices in X, ascending.
            expected_value: the model's expected log-odds over the training rows, the same for every row.

        Raises:
            ValueError: the model was loaded from a file saved without node statistics (see ``save_stats``).
        """
        if self._handle is None:
            raise RuntimeError("model is not trained or loaded")
        lib = library()
        ptr, idx, val, n = _csr(X)
        if X.shape[1] != lib.medsboost_num_features(self._handle):
            raise ValueError(
                f"X has {X.shape[1]} columns, the model {lib.medsboost_num_features(self._handle)}"
            )
        k = int(lib.medsboost_num_used_features(self._handle))
        columns = np.zeros(k, dtype=np.int32)
        lib.medsboost_used_features(self._handle, _ptr(columns, I32P))
        out = np.zeros((n, k + 1))
        status = lib.medsboost_shap(
            self._handle,
            n,
            _ptr(ptr, I64P),
            _ptr(idx, I32P),
            _ptr(val, F32P),
            int(self.params["threads"]),
            _ptr(out, F64P),
        )
        if status == 2:
            raise ValueError(
                "this model was loaded from a file saved without node statistics; "
                "save it with save_stats=True"
            )
        expected = float(out[0, k]) if n else float("nan")
        return out[:, :k], columns.astype(np.int64), expected

    @classmethod
    def load(cls, path, threads: int = 0) -> MedsBoost:
        model = cls(threads=threads)
        model._handle = library().medsboost_load(str(path).encode())
        if not model._handle:
            raise OSError(f"could not load a medsboost model from {path}")
        return model

    def free(self) -> None:
        if self._handle is not None:
            library().medsboost_free(self._handle)
            self._handle = None

    def __del__(self):
        with contextlib.suppress(Exception):  # interpreter shutdown
            self.free()
