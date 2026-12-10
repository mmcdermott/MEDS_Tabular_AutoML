from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import meds
import polars as pl
from meds_evaluation.schema import BINARY_CLASSIFICATION_SCHEMA_DICT
from mixins import TimeableMixin
from omegaconf import DictConfig


class BaseModel(ABC, TimeableMixin):
    """Defines the interface for a model that can be trained and evaluated via the launch_model script."""

    @abstractmethod
    def __init__(self):  # pragma: no cover
        pass

    @abstractmethod
    def train(self):  # pragma: no cover
        pass

    @abstractmethod
    def evaluate(self) -> float:  # pragma: no cover
        pass

    @abstractmethod
    def save_model(self, output_fp: Path):  # pragma: no cover
        pass

    @classmethod
    def initialize(cls: BaseModel, **kwargs) -> BaseModel:
        return cls(DictConfig(kwargs, flags={"allow_objects": True}))

    def predict(self, split: str = "held_out") -> pl.DataFrame:
        """Returns the predictions of a split, one row per label, in the order of the label files.

        Needs ``_predict(split)`` (labels and probabilities, in the iterators' order), the split iterators
        (``itrain``, ``ituning``, ``iheld_out``) and ``cfg.path.input_label_dir``.

        Raises:
            ValueError: If the split is unknown, or if the labels do not match the label files.
        """
        y_true, y_pred = self._predict(split)

        if split == meds.tuning_split:
            iterator = self.ituning
        elif split == meds.held_out_split:
            iterator = self.iheld_out
        elif split == meds.train_split:
            iterator = self.itrain
        else:
            raise ValueError(f"Invalid split for evaluation: {split}")
        _, cached_labels = iterator._load_ids_and_labels(load_ids=False, load_labels=True)
        parquet_files = [
            Path(self.cfg.path.input_label_dir) / split / f"{key}.parquet" for key in cached_labels
        ]
        labels = pl.concat([pl.read_parquet(fp) for fp in parquet_files])
        if "event_id" not in labels.schema:
            labels = labels.with_row_index("event_id")
        if "time" not in labels.schema:
            labels = labels.rename({"prediction_time": "time"})
        if "boolean_value" in labels.schema:
            labels = labels.rename({"boolean_value": "label"})
        predictions_df = pl.DataFrame(
            {
                "subject_id": labels["subject_id"],
                "prediction_time": labels["time"],
                "boolean_value": y_true,
                "predicted_boolean_value": y_pred.round(),
                "predicted_boolean_probability": y_pred,
                "event_id": labels["event_id"],
            },
            schema={**BINARY_CLASSIFICATION_SCHEMA_DICT, "event_id": pl.Int64},
        )
        if not (predictions_df["boolean_value"] == labels["label"]).all():
            mismatched_labels = predictions_df["boolean_value"] != labels["label"]
            raise ValueError(f"Label mismatch: {sum(mismatched_labels)} incorrect predictions")

        return predictions_df
