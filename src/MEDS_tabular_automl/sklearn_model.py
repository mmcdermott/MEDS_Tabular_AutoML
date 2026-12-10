import logging
from pathlib import Path
from pickle import dump

import meds
import numpy as np
import scipy.sparse as sp
from omegaconf import DictConfig
from sklearn.metrics import roc_auc_score

from .base_model import BaseModel
from .tabular_dataset import TabularDataset as SklearnIterator

logger = logging.getLogger(__name__)


class SklearnMatrix:
    """SklearnMatrix class for loading and processing data shards for use in SciKit-Learn models."""

    def __init__(self, data: sp.csr_matrix, labels: np.ndarray):
        """Initializes the SklearnMatrix with the provided configuration and data split.

        Args:
            data
        """
        self.data = data
        self.labels = labels

    def get_data(self):
        return self.data

    def get_label(self):
        return self.labels


class SklearnModel(BaseModel):
    """Class for configuring, training, and evaluating an SciKit-Learn model.

    This class utilizes the configuration settings provided to manage the training and evaluation
    process of an SKlearn model, ensuring the model is trained and validated using specified parameters
    and data splits. It supports training with in-memory data handling as well as direct streaming from
    disk using iterators.

    Args:
        cfg: The configuration settings for the model, including data paths, model parameters,
            and flags for data handling.

    Attributes:
        cfg: Configuration object containing all settings required for model operation.
        model: The SKlearn model.
        dtrain: The training dataset in Matrix format.
        dtuning: The tuning (validation) dataset in Matrix format.
        dheld_out: The held-out (test) dataset in Matrix format.
        itrain: Iterator for the training dataset.
        ituning: Iterator for the tuning dataset.
        iheld_out: Iterator for the held-out dataset.
        keep_data_in_memory: Flag indicating whether to keep all data in memory or stream from disk.
    """

    def __init__(self, cfg: DictConfig):
        """Initializes the SklearnClassifier with the provided configuration.

        Args:
            cfg: The configuration dictionary.
        """
        super().__init__()
        self.cfg = cfg
        self.keep_data_in_memory = cfg.data_loading_params.keep_data_in_memory

        self.itrain = None
        self.ituning = None
        self.iheld_out = None

        self.dtrain = None
        self.dtuning = None
        self.dheld_out = None

        self.model = cfg.model
        # check that self.model is a valid model
        if not hasattr(self.model, "fit"):
            raise ValueError("Model does not have a fit method.")

    def _build_data(self):
        """Builds necessary data structures for training."""
        if self.keep_data_in_memory:
            self._build_iterators()
            self._build_matrix_in_memory()
        else:
            self._build_iterators()

    def _fit_from_partial(self):
        """Fits model until convergence or maximum epochs."""
        if not hasattr(self.model, "partial_fit"):
            raise ValueError(
                f"Data is loaded in shards, but {self.model.__class__.__name__} does not support partial_fit."
            )
        classes = self.itrain.get_classes()
        best_auc = 0
        best_epoch = 0
        for epoch in range(self.cfg.training_params.epochs):
            # train on each all data
            for shard_idx in range(len(self.itrain._data_shards)):
                data, labels = self.itrain.get_data_shards(shard_idx)
                self.model.partial_fit(data, labels, classes=classes)
            # evaluate on tuning set
            auc = self.evaluate()
            # early stopping
            if auc > best_auc:
                best_auc = auc
                best_epoch = epoch
            if epoch - best_epoch > self.cfg.training_params.early_stopping_rounds:
                break

    def _train(self):
        """Trains the model."""
        if self.keep_data_in_memory:
            self.model.fit(self.dtrain.get_data(), self.dtrain.get_label())
        else:
            self._fit_from_partial()
        info = self.training_info()
        if info.get("converged") is False:
            logger.warning(
                f"{self.model.__class__.__name__} stopped at max_iter={info['max_iter']} before converging "
                f"(n_iter={info['n_iter']}); consider scaling the features or raising max_iter."
            )

    def training_info(self) -> dict:
        """Iterations of an iterative solver, when the model reports them (e.g. ``LogisticRegression``).

        ``n_iter``, ``max_iter`` and ``converged`` (``n_iter < max_iter``); empty for other models.

        Examples:
            >>> from types import SimpleNamespace
            >>> m = SklearnModel.__new__(SklearnModel)
            >>> m.model = SimpleNamespace(n_iter_=np.array([37]), max_iter=100)
            >>> m.training_info()
            {'n_iter': 37, 'max_iter': 100, 'converged': True}
            >>> m.model = SimpleNamespace(n_iter_=np.array([100]), max_iter=100)
            >>> m.training_info()["converged"]
            False
            >>> m.model = SimpleNamespace()
            >>> m.training_info()
            {}
        """
        n_iter, max_iter = getattr(self.model, "n_iter_", None), getattr(self.model, "max_iter", None)
        if n_iter is None or max_iter is None:
            return {}
        n_iter = int(np.max(n_iter))
        return {"n_iter": n_iter, "max_iter": int(max_iter), "converged": n_iter < int(max_iter)}

    def train(self):
        """Trains the model."""
        self._build_data()
        self._train()

    def _build_matrix_in_memory(self):
        """Builds the DMatrix from the data in memory."""
        self.dtrain = SklearnMatrix(*self.itrain.get_data())
        self.dtuning = SklearnMatrix(*self.ituning.get_data())
        self.dheld_out = SklearnMatrix(*self.iheld_out.get_data())

    def _build_iterators(self):
        """Builds the iterators for training, validation, and testing."""
        self.itrain = SklearnIterator(self.cfg, split="train")
        self.ituning = SklearnIterator(self.cfg, split="tuning")
        self.iheld_out = SklearnIterator(self.cfg, split="held_out")

    def _predict(self, split: str = "held_out") -> tuple[np.ndarray, np.ndarray]:
        """Returns the labels and positive-class probabilities of a split, in the iterator's order."""
        if split == meds.tuning_split:
            dsplit, isplit = self.dtuning, self.ituning
        elif split == meds.held_out_split:
            dsplit, isplit = self.dheld_out, self.iheld_out
        elif split == meds.train_split:
            dsplit, isplit = self.dtrain, self.itrain
        else:
            raise ValueError(f"Split {split} is not valid.")
        if not hasattr(self.model, "predict_proba"):
            raise ValueError(f"Model {self.model.__class__.__name__} does not have a predict_proba method.")
        if self.keep_data_in_memory:
            return np.asarray(dsplit.get_label()), self.model.predict_proba(dsplit.get_data())[:, 1]
        y_pred, y_true = [], []
        for shard_idx in range(len(isplit._data_shards)):
            data, labels = isplit.get_data_shards(shard_idx)
            y_pred.extend(self.model.predict_proba(data)[:, 1])
            y_true.extend(labels)
        return np.array(y_true), np.array(y_pred)

    def evaluate(self, split: str = "tuning") -> float:
        """Evaluates the model on a split.

        Returns:
            The evaluation metric as the ROC AUC score.
        """
        y_true, y_pred = self._predict(split)
        if len(y_pred) == 0 or len(y_true) == 0:
            raise ValueError("Predictions or true labels are empty.")
        return roc_auc_score(y_true, y_pred)

    def save_model(self, output_fp: Path):
        """Saves the model to the specified file path.

        Args:
            output_fp: The file path to save the model to.
        """
        # check if model has save method
        if not hasattr(self.model, "save_model"):
            logger.info(f"Model {self.model.__class__.__name__} does not have a save_model method.")
            logger.info("Model will be saved using pickle dump.")
            if output_fp.suffix != ".pkl":
                raise ValueError("Model file extension must be .pkl.")
            with open(output_fp, "wb") as f:
                dump(self.model, f, protocol=5)
        else:
            self.model.save_model(output_fp)
