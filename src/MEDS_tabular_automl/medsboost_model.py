import contextlib
import copy
import hashlib
import json
import logging
import os
import shutil
import time
from pathlib import Path

import meds
import numpy as np
import polars as pl
import scipy.sparse as sp

from . import medsboost
from .file_name import get_model_files
from .gbdt_model import GradientBoostedTreesModel
from .medsboost import BinnedMatrix, MedsBoost
from .medsboost.ensemble import MedsBoostEnsemble
from .tabular_dataset import TabularDataset

logger = logging.getLogger(__name__)


# Aggregations that share another's slot: a code's recency is one more alternative to its windowed counts.
SLOT_OF_AGG = {"code/recency": "code/count", "code/group_recency": "code/group_count"}


def _all_columns(it: TabularDataset) -> TabularDataset:
    """A copy of a split's loader that keeps every tabularized column (no code mask)."""
    full = copy.copy(it)
    full.codes_set = None
    full.code_masks = {agg: [True] * len(mask) for agg, mask in it.code_masks.items()}
    full.__dict__.pop("_code_index_cache", None)
    return full


def _kept_of_all(it: TabularDataset) -> np.ndarray:
    """Which columns of :func:`_all_columns`'s matrix the code masks of ``it`` keep."""
    files = get_model_files(it.cfg, it.split, it._data_shards[0])
    aggs = [
        f"static/{f.stem}" if f.stem in ("mean", "present") else f"{f.parent.stem}/{f.stem}" for f in files
    ]
    return np.concatenate([np.asarray(it.code_masks[agg], dtype=bool) for agg in aggs])


def _matrix_columns(it: TabularDataset):
    """(name, aggregation, is_static) of each column of the loaded matrix, in its order: the loader's, model
    files in `get_model_files` order, each filtered by its code mask."""
    names = it.get_all_column_names()  # f"{feature}/{agg}/{window}", before the code masks
    pos = 0
    for f in get_model_files(it.cfg, it.split, it._data_shards[0]):
        is_static = f.stem in ("mean", "present")
        agg = f"static/{f.stem}" if is_static else f"{f.parent.stem}/{f.stem}"
        mask = np.asarray(it.code_masks[agg])
        for name, keep in zip(names[pos : pos + len(mask)], mask, strict=True):
            if keep:
                yield name, agg, is_static
        pos += len(mask)


def column_slots(it: TabularDataset) -> np.ndarray:
    """One slot per (code, aggregation): all windows of a code's aggregation are alternatives; static columns
    -1. A code's code/recency column joins its code/count slot (see SLOT_OF_AGG), so each tree uses either one
    of its windowed counts or its recency.

    The column order is the loader's: model files in `get_model_files` order, each filtered by its code mask.
    """
    slot_of, keys = [], {}
    for name, agg, is_static in _matrix_columns(it):
        if is_static:
            slot_of.append(-1)
        else:
            slot_of.append(keys.setdefault((name.rsplit("/", 3)[0], SLOT_OF_AGG.get(agg, agg)), len(keys)))
    return np.asarray(slot_of, dtype=np.int32)


def _kept_columns(X_train, min_nnz: int) -> np.ndarray:
    """Indices of the columns with at least min_nnz stored training entries (see min_column_nnz)."""
    return np.flatnonzero(np.diff(sp.csc_matrix(X_train, dtype=np.float32).indptr) >= min_nnz)


def matrix_column_names(it: TabularDataset, min_column_nnz: int = 0) -> list[str]:
    """Names of the columns a model is trained on, in the order of ``MedsBoost.feature_importance``.

    Each name is ``f"{feature}/{agg}/{window}"``. Unlike ``it.get_all_column_names()``, it leaves out the
    columns the code masks (``tabularization.min_code_inclusion_count`` etc.) drop and, given the trial's
    ``model_launcher.min_column_nnz``, the rare columns medsboost drops (``it`` must then be the train split).
    """
    names = [name for name, _, _ in _matrix_columns(it)]
    if min_column_nnz > 1:
        X, _ = it.get_data()
        names = [names[i] for i in _kept_columns(X, min_column_nnz)]
    return names


class MedsBoostModel(GradientBoostedTreesModel):
    """Gradient-boosted trees with medsboost (`MEDS_tabular_automl.medsboost`), MEDS-Tab's sparse booster.

    Same data, splits and outputs as the XGBoost and LightGBM launchers. Training uses one column per
    (code, aggregation) per tree, drawn from precomputed layouts (`model.layouts`), and early-stops on the
    tuning split's log-loss. The data is loaded in memory.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> X = sp.random(600, 40, density=0.3, format="csc", random_state=0, dtype=np.float32)
        >>> y = (X[:, 0].toarray().ravel() + X[:, 1].toarray().ravel() > 0.6).astype(np.float32)
        >>> cfg = OmegaConf.create({
        ...     "data_loading_params": {"keep_data_in_memory": True},
        ...     "model": {"threads": 2, "num_leaves": 15, "min_child_samples": 5, "max_rounds": 40,
        ...               "early_stopping": 10},
        ... })
        >>> model = MedsBoostModel(cfg)
        >>> model._set_data((X[:400], y[:400]), (X[400:500], y[400:500]), (X[500:], y[500:]), slots=None)
        >>> model._train()
        >>> model.evaluate("held_out") > 0.9
        True
        >>> with tempfile.TemporaryDirectory() as d:
        ...     model.save_model(Path(d) / "medsboost.txt")
        ...     reloaded = MedsBoostModel(cfg)
        ...     reloaded.load_model(Path(d) / "medsboost.txt")
        ...     splits = ((X[:400], y[:400]), (X[400:500], y[400:500]), (X[500:], y[500:]))
        ...     reloaded._set_data(*splits, slots=None)
        ...     bool(np.allclose(reloaded._predict("held_out")[1], model._predict("held_out")[1]))
        True
        >>> model._predict("train")
        Traceback (most recent call last):
            ...
        ValueError: Invalid split for evaluation: train
    """

    def _build(self):
        """Loads every split in memory and computes the column slots."""
        if not medsboost.is_available():  # fail before spending minutes loading the data
            raise ImportError(
                f"{medsboost.NOT_BUILT} Or choose a launcher that needs no compiled library, e.g. "
                "model_launcher=lightgbm."
            )
        start = time.perf_counter()
        self._build_iterators()
        if self._stream_binned():
            self._build_binned()
            logger.info(
                f"medsboost: binned train/tuning shard by shard in {time.perf_counter() - start:.1f}s"
            )
            return
        if not self.keep_data_in_memory:
            logger.warning("medsboost loads the data in memory; ignoring keep_data_in_memory=False.")
        self._set_data(
            self.itrain.get_data(),
            self.ituning.get_data(),
            self.iheld_out.get_data(),
            slots=column_slots(self.itrain),
        )
        self._drop_rare_columns(int(self.cfg.get("min_column_nnz") or 0))
        if self._ensemble_members() > 1:
            self.groups = (self._subject_ids(self.itrain), self._subject_ids(self.ituning))
        logger.info(f"medsboost: loaded train/tuning/held_out in {time.perf_counter() - start:.1f}s")

    def _stream_binned(self) -> bool:
        """Whether to bin the data shard by shard (``stream_binned``)."""
        return bool(self.cfg.get("stream_binned", False))

    def _model_params(self) -> dict:
        return dict(self.cfg.model) if self.cfg.get("model") is not None else {}

    def _build_binned(self):
        """Bins the training rows shard by shard into medsboost's compact store: the float matrices never
        exist whole. The splits scored after training are binned the same way, with the training bins.

        A single model gets the train split and the tuning split (binned with the training bins). An ensemble
        gets one matrix that its members share: the train split, followed by the tuning split with
        ``ensemble.pool_tuning``, with the subject id of each row.

        With ``data_loading_params.cache_matrices`` (and no imputer or scaler), the binned matrices are also
        written under ``cache_dir``, so the later trials of a sweep load them instead of reading and binning
        the shards again (see :meth:`_binned_cache`). A single model then bins every column, and each trial
        makes the columns its code masks drop unusable, so trials with different code thresholds share it.
        """
        ensemble = self._ensemble_members() > 1
        splits = [self.itrain]
        if ensemble and self.cfg.ensemble.get("pool_tuning", False):
            splits.append(self.ituning)
        # The bins depend on the profile, so on the training prevalence: read the labels first.
        y_all = []
        for it in splits:
            labels = it._load_labels()
            y_all += [np.asarray(labels[s]) for s in it._data_shards]
        y_all = np.concatenate(y_all)
        prevalence = float(y_all.mean()) if len(y_all) else 0.0
        params = self._model_params()
        model = self._ensemble(params) if ensemble else MedsBoost(**params)
        bp = model.binning_params(prevalence)
        sample_k = int(self.cfg.get("bin_sample_k") or 4096)
        min_nnz = int(self.cfg.get("min_column_nnz") or 0)
        self._cache = self._binned_cache(splits, bp["max_bin"], sample_k, min_nnz, all_columns=not ensemble)
        self._keep = _kept_of_all(self.itrain) if self._cache is not None and not ensemble else None
        its = (self.itrain, self.ituning, self.iheld_out)
        self._sources = {it.split: it if self._keep is None else _all_columns(it) for it in its}
        self.slots = column_slots(self._sources[self.itrain.split])
        train, y_train = self._load_binned("train", threads=bp["threads"])
        if train is None:
            train = BinnedMatrix(
                len(self.slots), max_bin=bp["max_bin"], sample_k=sample_k, threads=bp["threads"]
            )
            y_train = np.concatenate([self._add_shards(self._sources[it.split], train) for it in splits])
            train.finish()
            if min_nnz > 1 and self._keep is None:
                usable = train.drop_rare(min_nnz)
                logger.info(
                    f"medsboost: {usable} usable columns of {len(self.slots)} (min_column_nnz={min_nnz})"
                )
            self._save_binned("train", train, y_train)
        logger.info(f"medsboost: binned store {train.stats}")
        # Empty matrices with the training bins, for the splits scored after training (the training
        # matrix's data goes to the trainer).
        self._eval_bins = {meds.held_out_split: BinnedMatrix.frozen(train)}
        self._binned_scores = {}
        self.groups = None
        if ensemble:
            self._eval_bins[meds.tuning_split] = BinnedMatrix.frozen(train)
            groups = np.concatenate([self._subject_ids(it) for it in splits])
            self.binned = (train, y_train, groups)
            return
        tuning, y_tuning = self._load_binned(meds.tuning_split, frozen_from=train)
        if tuning is None:
            tuning = BinnedMatrix.frozen(train)
            y_tuning = self._add_shards(self._sources[meds.tuning_split], tuning)
            tuning.finish()
            self._save_binned(meds.tuning_split, tuning, y_tuning)
        if self._keep is not None:
            if min_nnz > 1:
                train.drop_rare(min_nnz)
            usable = train.keep_columns(self._keep)
            logger.info(f"medsboost: {usable} usable columns of {len(self.slots)} binned")
        self.binned = (train, y_train, tuning, y_tuning)

    def _binned_cache(
        self, train_splits: list, max_bin: int, sample_k: int, min_nnz: int, all_columns: bool = False
    ) -> Path | None:
        """The directory of this run's binned matrices under ``cache_dir`` (None: no cache).

        Its name is a digest of everything the matrices depend on: each split's input files (paths, sizes,
        mtimes, as the matrix cache), the kept columns, the splits pooled for training and the binning
        settings. A sweep whose trials share these (any hyperparameters but ``max_bin``, whose profile
        default depends only on the prevalence) bins its data once; files that change invalidate it.
        """
        if not self.cfg.get("data_loading_params", {}).get("cache_matrices", False):
            return None
        its = (self.itrain, self.ituning, self.iheld_out)
        if any(
            getattr(it, "imputer", None) is not None or getattr(it, "scaler", None) is not None for it in its
        ):
            return None
        key = {
            "version": 1,
            "train": [it.split for it in train_splits],
            "inputs": {it.split: it.input_fingerprint() for it in its},
            "columns": "all" if all_columns else self.itrain.columns_fingerprint(),
            "max_bin": int(max_bin),
            "sample_k": int(sample_k),
            "min_column_nnz": 0 if all_columns else int(min_nnz),
        }
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
        return Path(self.cfg.path.cache_dir) / "binned" / f"medsboost-{digest}"

    def _load_binned(self, name: str, threads: int = 0, frozen_from: BinnedMatrix | None = None):
        """A cached binned matrix and its labels, or (None, None) when there is none (or it is unreadable)."""
        cache = getattr(self, "_cache", None)
        if cache is None or not (cache / name).is_dir():
            return None, None
        start = time.perf_counter()
        error = None
        try:
            matrix = BinnedMatrix.load(cache / name, threads=threads, frozen_from=frozen_from)
            y = np.load(cache / name / "y.npy")
        except (OSError, ValueError, RuntimeError) as e:
            error = str(e)
        if error is not None:
            # Removed (after the exception, which holds the memory-mapped files open on Windows) so that
            # the matrix binned again replaces it.
            logger.warning(
                f"medsboost: binning the {name} rows again; the cached ones in {cache} are unusable: {error}"
            )
            stale = cache / f".stale.{name}.{os.getpid()}.{time.time_ns()}"
            with contextlib.suppress(OSError):
                (cache / name).rename(stale)
            shutil.rmtree(stale, ignore_errors=True)
            return None, None
        logger.info(
            f"medsboost: loaded the binned {name} rows from {cache} in {time.perf_counter() - start:.1f}s"
        )
        return matrix, y

    def _save_binned(self, name: str, matrix: BinnedMatrix, y: np.ndarray) -> None:
        """Writes a binned matrix and its labels to the cache (atomically: a trial finishing the same matrix
        first wins).

        A failure (e.g. a full disk) only costs the next trials the binning.
        """
        cache = getattr(self, "_cache", None)
        if cache is None or (cache / name).exists():
            return
        tmp = cache.parent / f".{cache.name}.{name}.{os.getpid()}.{time.time_ns()}"
        try:
            matrix.save(tmp)
            np.save(tmp / "y.npy", np.asarray(y))
            cache.mkdir(parents=True, exist_ok=True)
            tmp.rename(cache / name)
            logger.info(f"medsboost: cached the binned {name} rows in {cache}")
        except OSError as e:
            if not (cache / name).exists():
                logger.warning(f"medsboost: could not cache the binned {name} rows in {cache}: {e}")
            shutil.rmtree(tmp, ignore_errors=True)

    @staticmethod
    def _add_shards(it: TabularDataset, matrix: BinnedMatrix) -> np.ndarray:
        """Adds a split's shards to a BinnedMatrix one at a time; returns their labels."""
        ys = []
        for i in range(len(it._data_shards)):
            X, y = it.get_data_shards(i)
            matrix.add(X)
            ys.append(np.asarray(y, dtype=np.float32))
            del X
        return np.concatenate(ys)

    def _predict_binned(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        """Labels and probabilities of a split scored from its binned rows (cached, or binned from its shards
        once): the same scores as from the float rows."""
        if split in self._binned_scores:
            return self._binned_scores[split]
        template = self._eval_bins.pop(split)
        start = time.perf_counter()
        rows, y = self._load_binned(split, frozen_from=template)
        if rows is None:
            rows = template
            y = self._add_shards(self._sources[split], rows)
            rows.finish()
            self._save_binned(split, rows, y)
        p = self.model.predict_proba_binned(rows)
        rows.free()
        template.free()
        logger.info(
            f"medsboost: scored the {split} split from its bins in {time.perf_counter() - start:.1f}s"
        )
        self._binned_scores[split] = (y, p)
        return y, p

    def _predict_shards(self, it: TabularDataset) -> tuple[np.ndarray, np.ndarray]:
        """Labels and probabilities of a split, reading and scoring one shard at a time."""
        ys, ps = [], []
        for i in range(len(it._data_shards)):
            X, y = it.get_data_shards(i)
            ys.append(np.asarray(y))
            ps.append(self.model.predict_proba(X))
            del X
        return np.concatenate(ys), np.concatenate(ps)

    @staticmethod
    def _subject_ids(it: TabularDataset) -> np.ndarray:
        """The subject id of each loaded row of a split, in the loader's order (label shards, then rows)."""
        label_dir = Path(it.cfg.path.input_label_dir) / it.split
        return np.concatenate(
            [
                pl.read_parquet((label_dir / shard).with_suffix(".parquet"), columns=["subject_id"])[
                    "subject_id"
                ].to_numpy()
                for shard in it._data_shards
            ]
        )

    def _ensemble_members(self) -> int:
        ensemble = self.cfg.get("ensemble")
        return int(ensemble.get("members") or 1) if ensemble is not None else 1

    def _drop_rare_columns(self, min_nnz: int):
        """Drops the columns with fewer than min_nnz nonzero training rows from every split (and their slots).

        Such columns are rarely split on, yet each tree scans them; dropping them speeds training up.

        Examples:
            >>> X = sp.csc_matrix(np.array([[1, 0, 2], [1, 0, 0], [1, 3, 0]], dtype=np.float32))
            >>> cfg = OmegaConf.create({"data_loading_params": {"keep_data_in_memory": True}})
            >>> model = MedsBoostModel(cfg)
            >>> model._set_data((X, [0, 1, 0]), (X, [0, 1, 0]), (X, [0, 1, 0]), slots=np.array([0, 1, 1]))
            >>> model._drop_rare_columns(2)
            >>> model.dtrain[0].toarray().tolist(), model.slots.tolist()
            ([[1.0], [1.0], [1.0]], [0])
        """
        if min_nnz <= 1:
            return
        keep = _kept_columns(self.dtrain[0], min_nnz)
        logger.info(
            f"medsboost: keeping {len(keep)} of {self.dtrain[0].shape[1]} columns (min_column_nnz={min_nnz})"
        )
        self.dtrain = (self.dtrain[0][:, keep], self.dtrain[1])
        self.dtuning = (self.dtuning[0][:, keep], self.dtuning[1])
        self.dheld_out = (self.dheld_out[0][:, keep], self.dheld_out[1])
        if self.slots is not None:
            self.slots = np.asarray(self.slots)[keep]

    def _set_data(self, train, tuning, held_out, slots):
        def as_float(X):
            return sp.csc_matrix(X, dtype=np.float32)

        self.dtrain = (as_float(train[0]), np.asarray(train[1]))
        self.dtuning = (as_float(tuning[0]), np.asarray(tuning[1]))
        self.dheld_out = (as_float(held_out[0]), np.asarray(held_out[1]))
        self.slots = slots
        # Subject ids of the (train, tuning) rows; set by _build when an ensemble is configured.
        self.groups = None

    def _train(self):
        """Trains with early stopping on the tuning split; keeps the best tree count.

        With ``ensemble.members`` > 1, trains a ``MedsBoostEnsemble`` instead: every member early-stops on its
        own ``ensemble.stop_fraction`` of the subjects of the training rows (train, or train+tuning with
        ``ensemble.pool_tuning``) rather than on the tuning split.

        Examples:
            >>> rng = np.random.default_rng(0)
            >>> X = sp.random(900, 40, density=0.3, format="csc", random_state=0, dtype=np.float32)
            >>> y = (X[:, 0].toarray().ravel() + X[:, 1].toarray().ravel() > 0.6).astype(np.float32)
            >>> cfg = OmegaConf.create({
            ...     "data_loading_params": {"keep_data_in_memory": True},
            ...     "model": {"threads": 2, "num_leaves": 15, "min_child_samples": 5, "max_rounds": 40,
            ...               "early_stopping": 10, "seed": 1},
            ...     "ensemble": {"members": 4, "member_params": [{"num_leaves": 7}, {}], "stop_fraction": 0.2,
            ...                  "pool_tuning": True},
            ... })
            >>> model = MedsBoostModel(cfg)
            >>> model._set_data((X[:600], y[:600]), (X[600:750], y[600:750]), (X[750:], y[750:]), slots=None)
            >>> model.groups = (np.repeat(np.arange(200), 3), np.repeat(np.arange(200, 250), 3))
            >>> model._train()
            >>> len(model.model.models), model.evaluate("held_out") > 0.9
            (4, True)
            >>> with tempfile.TemporaryDirectory() as d:
            ...     model.save_model(Path(d) / "medsboost.txt")
            ...     reloaded = MedsBoostModel(cfg)
            ...     reloaded.load_model(Path(d) / "medsboost.txt")
            ...     reloaded._set_data((X[:600], y[:600]), (X[600:750], y[600:750]), (X[750:], y[750:]), None)
            ...     bool(np.allclose(reloaded._predict("held_out")[1], model._predict("held_out")[1]))
            True
        """
        params = self._model_params()
        start = time.perf_counter()
        members = self._ensemble_members()
        if getattr(self, "binned", None) is not None and members > 1:
            train, y, groups = self.binned
            self._warn_pool_tuning()
            self.model = self._ensemble(params).fit_binned(train, y, groups, slots=self.slots)
            train.free()
            self.binned = None
            self._log_ensemble(start)
            return
        if getattr(self, "binned", None) is not None:
            train, y_train, tuning, y_tuning = self.binned
            self.model = MedsBoost(**params).fit_binned(train, y_train, tuning, y_tuning, slots=self.slots)
            self.tuning_scores = (y_tuning, 1.0 / (1.0 + np.exp(-self.model.tuning_raw)))
            train.free()
            tuning.free()
            self.binned = None
            logger.info(
                f"medsboost: kept {self.model.num_trees} trees (best on tuning) of "
                f"{self.model.info['trees_trained']} after {time.perf_counter() - start:.1f}s "
                f"({self.model.info['precision']} histograms)"
            )
            if getattr(self, "_keep", None) is not None:
                self._predict_binned(meds.held_out_split)
                self.model.keep_columns(self._keep)
            return
        if members <= 1:
            self.model = MedsBoost(**params).fit(*self.dtrain, *self.dtuning, slots=self.slots)
            logger.info(
                f"medsboost: kept {self.model.num_trees} trees (best on tuning) of "
                f"{self.model.info['trees_trained']} after {time.perf_counter() - start:.1f}s "
                f"({self.model.info['precision']} histograms)"
            )
            return

        (X_tr, y_tr), (X_tu, y_tu) = self.dtrain, self.dtuning
        g_tr, g_tu = self.groups if self.groups is not None else (None, None)
        if g_tr is None:
            logger.warning("medsboost ensemble: no subject ids; each row is treated as its own subject.")
            g_tr = np.arange(X_tr.shape[0])
            g_tu = np.arange(X_tr.shape[0], X_tr.shape[0] + X_tu.shape[0])
        if self._warn_pool_tuning():
            X = sp.vstack([X_tr, X_tu]).tocsr()
            y = np.concatenate([np.asarray(y_tr), np.asarray(y_tu)])
            groups = np.concatenate([np.asarray(g_tr), np.asarray(g_tu)])
        else:
            X, y, groups = sp.csr_matrix(X_tr), np.asarray(y_tr), np.asarray(g_tr)
        self.model = self._ensemble(params).fit(X, y, groups, slots=self.slots)
        self._log_ensemble(start)

    def _ensemble(self, params: dict) -> MedsBoostEnsemble:
        """The configured ensemble (``ensemble``), not yet trained."""
        ens = self.cfg.ensemble
        return MedsBoostEnsemble(
            members=self._ensemble_members(),
            member_params=[dict(p) for p in (ens.get("member_params") or [])],
            stop_fraction=float(ens.get("stop_fraction", 0.11)),
            base_params=params,
        )

    def _warn_pool_tuning(self) -> bool:
        """Whether the ensemble trains on train+tuning (``ensemble.pool_tuning``), with a warning if so."""
        if not self.cfg.ensemble.get("pool_tuning", False):
            return False
        logger.warning(
            "medsboost ensemble: pool_tuning trains on train+tuning, so the reported tuning AUROC is "
            "in-sample. Use it for single runs, not to compare sweep trials."
        )
        return True

    def _log_ensemble(self, start: float) -> None:
        info = self.model.info
        logger.info(
            f"medsboost ensemble: {info['members']} members (learning rates {info['learning_rates']}) kept "
            f"{info['trees']} trees (profiles {info['profiles']}, {info['precisions']} histograms) after "
            f"{time.perf_counter() - start:.1f}s"
        )

    def _predict(self, split="held_out") -> tuple[np.ndarray, np.ndarray]:
        """Returns labels and predicted probabilities."""
        if split == meds.tuning_split and getattr(self, "tuning_scores", None) is not None:
            return self.tuning_scores
        if (
            self.dtrain is None
            and self.itrain is not None
            and split in (meds.tuning_split, meds.held_out_split)
        ):
            if split in getattr(self, "_binned_scores", {}) or split in getattr(self, "_eval_bins", {}):
                return self._predict_binned(split)
            return self._predict_shards(self.ituning if split == meds.tuning_split else self.iheld_out)
        if split == meds.tuning_split:
            X, y = self.dtuning
        elif split == meds.held_out_split:
            X, y = self.dheld_out
        else:
            raise ValueError(f"Invalid split for evaluation: {split}")
        return y, self.model.predict_proba(X)

    def save_model(self, output_fp: Path):
        """Saves the model in medsboost's text format (an ensemble: one file per member and a manifest)."""
        self.model.save(output_fp)

    def load_model(self, model_fp: Path):
        threads = int(self.cfg.model.get("threads", 0)) if self.cfg.get("model") is not None else 0
        if MedsBoostEnsemble.is_ensemble_file(model_fp):
            self.model = MedsBoostEnsemble.load(model_fp, threads=threads)
        else:
            self.model = MedsBoost.load(model_fp, threads=threads)
