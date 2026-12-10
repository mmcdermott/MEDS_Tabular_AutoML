import json
import logging
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from .. import LAUNCH_MODEL_CFG, train_subset

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=str(LAUNCH_MODEL_CFG.parent), config_name=LAUNCH_MODEL_CFG.stem)
def main(cfg: DictConfig) -> float:
    """Optimizes the model based on the provided configuration.

    Args:
        cfg: The configuration dictionary specifying model and training parameters.

    Returns:
        The evaluation result as the ROC AUC score on the held-out test set.
    """
    train_subset.apply(cfg)

    try:
        cfg.tabularization._resolved_codes  # noqa: B018
    except ValueError as e:
        logger.warning(f"No codes meet loading criteria, trial returning 0 AUC: {e!s}")
        return 0.0

    model_launcher = hydra.utils.instantiate(cfg.model_launcher)

    model_launcher.train()
    auc = model_launcher.evaluate()

    # Make output model directory
    path_cfg = model_launcher.cfg.path
    model_filename = f"{path_cfg.model_file_stem}{path_cfg.model_file_extension}"
    model_config_hash = abs(hash(json.dumps(OmegaConf.to_container(cfg), sort_keys=True)))
    trial_output_dir = Path(path_cfg.sweep_results_dir) / str(model_config_hash)
    trial_output_dir.mkdir(parents=True, exist_ok=True)

    # save model
    model_launcher.save_model(trial_output_dir / model_filename)

    # Write the trial's predictions while its model and data are loaded: the evaluation callback copies
    # them with the best trial instead of reloading the model and every split afterwards.
    if hasattr(model_launcher, "_predict"):
        for split in cfg.get("prediction_splits", []):
            model_launcher.predict(split).write_parquet(trial_output_dir / f"{split}_predictions.parquet")

    # Solver iterations (scikit-learn models), to tell a converged fit from one cut at max_iter.
    if hasattr(model_launcher, "training_info") and (info := model_launcher.training_info()):
        (trial_output_dir / "training_info.json").write_text(json.dumps(info))

    # save model config
    config_fp = trial_output_dir / f"{cfg.path.config_log_stem}.log"
    with open(config_fp, "w") as f:
        # TODO: Check for OmegaConf.save
        f.write(OmegaConf.to_yaml(cfg))

    # save model performance
    model_performance_fp = trial_output_dir / f"{cfg.path.performance_log_stem}.log"
    with open(model_performance_fp, "w") as f:
        # TODO: Use JSON hre, not CSV.
        f.write("trial_name,tuning_auc,test_auc\n")
        f.write(
            f"{trial_output_dir.stem},{model_launcher.evaluate()},"
            f"{model_launcher.evaluate(split='held_out')}\n"
        )

    logger.debug(f"Model config and performance logged to {config_fp} and {model_performance_fp}")
    return auc


def with_launcher(argv: list[str], launcher: str) -> list[str]:
    """Adds ``model_launcher=<launcher>`` to command-line arguments that do not choose a launcher.

    Examples:
        >>> with_launcher(["meds-tab-xgboost", "--multirun", "task_name=x"], "xgboost")
        ['meds-tab-xgboost', '--multirun', 'task_name=x', 'model_launcher=xgboost']
        >>> with_launcher(["meds-tab-xgboost", "model_launcher=lightgbm"], "xgboost")
        ['meds-tab-xgboost', 'model_launcher=lightgbm']
    """
    if any(arg.lstrip("+~").startswith("model_launcher=") for arg in argv[1:]):
        return argv
    return [*argv, f"model_launcher={launcher}"]


def xgboost_main():
    """``meds-tab-xgboost``: ``meds-tab-model`` with XGBoost unless another launcher is given.

    The default launcher of ``meds-tab-model`` is medsboost; this command keeps training XGBoost, as its name
    says.
    """
    sys.argv = with_launcher(sys.argv, "xgboost")
    return main()
