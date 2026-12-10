import hydra
import polars as pl
import pytest
from hydra import compose, initialize
from omegaconf import DictConfig

from MEDS_tabular_automl.lightgbm_model import LightGBMModel
from MEDS_tabular_automl.medsboost_model import MedsBoostModel
from MEDS_tabular_automl.sklearn_model import SklearnModel
from MEDS_tabular_automl.xgboost_model import XGBoostModel
from tests.test_integration import run_command


@pytest.mark.parametrize(
    "model_launcher_override",
    [
        "xgboost",
        "lightgbm",
        "medsboost",
        "medsboost_mix6",
        "sparsegb",  # deprecated alias of medsboost
        "sgd_classifier",
        "knn_classifier",
        "logistic_regression",
        "random_forest_classifier",
        "autogluon",
    ],
)
@pytest.mark.parametrize("imputer", ["default", "mean_imputer", "mode_imputer", "median_imputer"])
@pytest.mark.parametrize("normalization", ["standard_scaler", "max_abs_scaler"])
def test_model_config(model_launcher_override, imputer, normalization, tmp_path):
    input_dir = "/foo/"
    code_metadata_fp = str(tmp_path / "codes.parquet")
    model_launcher_config_kwargs = {
        "input_dir": input_dir,
        "output_dir": "/bar/",
        "output_model_dir": "/baz/",
        "input_label_dir": "/labels/",
        "++tabularization.filtered_code_metadata_fp": code_metadata_fp,
        "++tabularization.min_code_inclusion_count": "0",
        "task_name": "foo_bar",
    }
    pl.DataFrame({"code": ["E", "D", "A"], "count": [4, 3, 2]}).write_parquet(code_metadata_fp)

    with initialize(version_base=None, config_path="../src/MEDS_tabular_automl/configs/"):
        overrides = [
            f"model_launcher={model_launcher_override}",
            # Config group overrides (the dotted `data_processing_params.imputer=...` would only set a string).
            f"model_launcher/data_processing_params/imputer@data_processing_params.imputer={imputer}",
            "model_launcher/data_processing_params/normalization@data_processing_params.normalization="
            f"{normalization}",
        ] + [f"{k}={v}" for k, v in model_launcher_config_kwargs.items()]
        cfg = compose(config_name="launch_model", overrides=overrides, return_hydra_config=True)

    model_launcher = hydra.utils.instantiate(cfg.model_launcher)
    match model_launcher_override:
        case "xgboost":
            assert isinstance(model_launcher, XGBoostModel), (
                "model_launcher should be an instance of XGBoostModel"
            )
        case "medsboost":
            assert isinstance(model_launcher, MedsBoostModel), (
                "model_launcher should be an instance of MedsBoostModel"
            )
        case "medsboost_mix6":
            assert isinstance(model_launcher, MedsBoostModel), (
                "model_launcher should be an instance of MedsBoostModel"
            )
            ens = cfg.model_launcher.ensemble
            assert ens.members == 6 and ens.pool_tuning and ens.stop_fraction == 0.11
            assert [dict(p) for p in ens.member_params][1] == {}
            assert ens.member_params[0].learning_rate == "auto"
            assert cfg.model_launcher.model.profile == "auto", "mix6 keeps medsboost's model settings"
        case "sparsegb":
            assert isinstance(model_launcher, MedsBoostModel), (
                "the deprecated sparsegb launcher should still build a MedsBoostModel"
            )
            assert type(model_launcher).__name__ == "SparseGBModel"
        case "lightgbm":
            assert isinstance(model_launcher, LightGBMModel), (
                "model_launcher should be an instance of LightGBMModel"
            )
        case "autogluon":
            assert isinstance(model_launcher, DictConfig), (
                "model_launcher should be a DictConfig for autogluon"
            )
        case _:
            assert isinstance(model_launcher, SklearnModel), (
                "model_launcher should be an instance of SklearnModel"
            )
    assert cfg.tabularization.window_sizes
    assert cfg.data_processing_params.normalization.normalizer._target_.startswith("sklearn.preprocessing.")


def test_generate_subsets_configs():
    input_dir = "blah"
    _, stdout_ws = run_command("generate-subsets", ["[30d]"], {}, "generate-subsets window_sizes")
    run_command("generate-subsets", ["[static/present]"], {}, "generate-subsets aggs")
    xgboost_config_kwargs = {
        "input_dir": input_dir,
        "output_dir": "blah",
        "do_overwrite": False,
        "seed": 1,
        "hydra.verbose": True,
        "tqdm": False,
        "tabularization.min_code_inclusion_count": 1,
        "tabularization.window_sizes": f"{stdout_ws.strip()}",
    }

    with initialize(version_base=None, config_path="../src/MEDS_tabular_automl/configs/"):
        overrides = [f"{k}={v}" for k, v in xgboost_config_kwargs.items()]
        cfg = compose(config_name="launch_model", overrides=overrides)
    assert cfg.tabularization.window_sizes
