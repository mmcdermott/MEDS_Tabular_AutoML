import glob
import json
import shutil
import subprocess
from io import StringIO
from pathlib import Path

import hydra
import meds
import numpy as np
import polars as pl
import scipy.sparse as sp
from hydra import compose, initialize
from hydra.core.utils import setup_globals
from meds_evaluation.schema import validate_binary_classification_schema
from omegaconf import OmegaConf

from MEDS_tabular_automl import medsboost
from MEDS_tabular_automl.describe_codes import get_feature_columns
from MEDS_tabular_automl.file_name import list_subdir_files
from MEDS_tabular_automl.medsboost_model import matrix_column_names
from MEDS_tabular_automl.tabular_dataset import TabularDataset
from MEDS_tabular_automl.utils import (
    VALUE_AGGREGATIONS,
    get_events_df,
    get_feature_names,
    get_shard_prefix,
    get_unique_time_events_df,
    load_matrix,
)
from tests.test_tabularize import (
    CODE_COLS,
    EXPECTED_STATIC_FILES,
    MEDS_OUTPUTS,
    NUM_SHARDS,
    SPLITS_JSON,
    STATIC_MEAN_COLS,
    STATIC_PRESENT_COLS,
    VALUE_COLS,
)

# The aggregations these tests check (the defaults before code/recency and the leaner default set).
AGGS = "[static/present,static/mean,code/count,value/count,value/sum,value/sum_sqd,value/min,value/max]"


def run_command(script: str, args: list[str], hydra_kwargs: dict[str, str], test_name: str):
    command_parts = [script] + args + [f"{k}={v}" for k, v in hydra_kwargs.items()]
    command_out = subprocess.run(" ".join(command_parts), shell=True, capture_output=True)
    stderr = command_out.stderr.decode()
    stdout = command_out.stdout.decode()
    if command_out.returncode != 0:
        raise AssertionError(f"{test_name} failed!\nstdout:\n{stdout}\nstderr:\n{stderr}")
    return stderr, stdout


def test_integration(tmp_path):
    # Step 0: Setup Environment
    input_dir = Path(tmp_path) / "input_dir"
    output_dir = Path(tmp_path) / "output_dir"
    input_label_dir = Path(tmp_path) / "label_dir"
    output_model_dir = Path(tmp_path) / "output_model_dir"

    shared_config = {
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "do_overwrite": False,
        "seed": 1,
        "hydra.verbose": True,
        "tqdm": False,
    }

    describe_codes_config = {**shared_config}

    with initialize(version_base=None, config_path="../src/MEDS_tabular_automl/configs/"):
        overrides = [f"{k}={v}" for k, v in describe_codes_config.items()]
        cfg = compose(config_name="describe_codes", overrides=overrides)

    # Create the directories
    (output_dir).mkdir(parents=True, exist_ok=True)

    # Store MEDS outputs
    all_data = []
    for split, data in MEDS_OUTPUTS.items():
        file_path = input_dir / f"{split}.parquet"
        file_path.parent.mkdir(exist_ok=True, parents=True)
        df = pl.read_csv(StringIO(data)).with_columns(pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M:%S%.f"))
        df.write_parquet(file_path)
        all_data.append(df)
        assert file_path.exists()

    # meds-tab-describe fits code metadata on the training subjects listed in the subject splits file
    subject_splits_fp = input_dir.parent / meds.subject_splits_filepath
    subject_splits_fp.parent.mkdir(parents=True, exist_ok=True)
    pl.concat(
        [
            df.select(meds.SubjectSplitSchema.subject_id_name)
            .unique()
            .with_columns(pl.lit(split.split("/")[0]).alias(meds.SubjectSplitSchema.split_name))
            for split, df in zip(MEDS_OUTPUTS, all_data, strict=True)
        ]
    ).write_parquet(subject_splits_fp)

    all_data = pl.concat(all_data, how="diagonal_relaxed").sort(by=["subject_id", "time"])

    # Check the files are not empty
    meds_files = list_subdir_files(Path(cfg.input_dir), "parquet")
    assert len(list_subdir_files(Path(cfg.input_dir), "parquet")) == 4, (
        "MEDS train split Data Files Should be 4!"
    )
    for f in meds_files:
        assert pl.read_parquet(f).shape[0] > 0, "MEDS Data Tabular Dataframe Should not be Empty!"
    split_json = json.load(StringIO(SPLITS_JSON))
    splits_fp = input_dir / ".shards.json"
    json.dump(split_json, splits_fp.open("w"))

    # Step 1: Run the describe_codes script
    stderr, stdout = run_command(
        "meds-tab-describe",
        [],
        describe_codes_config,
        "describe_codes",
    )

    assert Path(cfg.output_filepath).is_file()

    feature_columns = get_feature_columns(cfg.output_filepath)
    assert get_feature_names("code/count", feature_columns) == sorted(CODE_COLS)
    assert get_feature_names("static/present", feature_columns) == sorted(STATIC_PRESENT_COLS)
    assert get_feature_names("static/mean", feature_columns) == sorted(STATIC_MEAN_COLS)
    for value_agg in VALUE_AGGREGATIONS:
        assert get_feature_names(value_agg, feature_columns) == sorted(VALUE_COLS)

    # Labels: one per unique event time, laid out like the data (<split>/<shard>.parquet). With a label at
    # every event time, each tabularized block has one row per unique event time of its shard.
    df = get_unique_time_events_df(get_events_df(all_data.lazy(), feature_columns)).collect()
    pseudo_labels = pl.Series(([0, 1] * df.shape[0])[: df.shape[0]])
    df = df.with_columns(pl.Series(name="boolean_value", values=pseudo_labels))
    df = df.select("subject_id", pl.col("time").alias("prediction_time"), "boolean_value")
    for med_fp in meds_files:
        label_fp = input_label_dir / Path(med_fp).relative_to(input_dir)
        label_fp.parent.mkdir(parents=True, exist_ok=True)
        shard_subjects = pl.read_parquet(med_fp, columns=["subject_id"])["subject_id"].unique()
        df.filter(pl.col("subject_id").is_in(shard_subjects.implode())).write_parquet(label_fp)
    shared_config["input_label_dir"] = str(input_label_dir.resolve())

    # Step 2: Run the static data tabularization script
    tabularize_static_config = {
        **shared_config,
        "tabularization.min_code_inclusion_count": 1,
        "tabularization.window_sizes": "[30d,365d,full]",
        "tabularization.aggs": AGGS,
    }
    stderr, stdout = run_command(
        "meds-tab-tabularize-static",
        [],
        tabularize_static_config,
        "tabularization",
    )
    with initialize(version_base=None, config_path="../src/MEDS_tabular_automl/configs/"):
        overrides = [f"{k}={v}" for k, v in tabularize_static_config.items()]
        cfg = compose(config_name="tabularization", overrides=overrides)

    output_dir = Path(cfg.output_dir) / "tabularize"

    output_files = list(output_dir.glob("**/static/**/*.npz"))
    actual_files = [get_shard_prefix(output_dir, each) + ".npz" for each in output_files]
    assert set(actual_files) == set(EXPECTED_STATIC_FILES)
    # Check the files are not empty
    for f in output_files:
        static_matrix = load_matrix(f)
        assert static_matrix.shape[0] > 0, "Static Data Tabular Dataframe Should not be Empty!"
        expected_num_cols = len(get_feature_names(f"static/{f.stem}", feature_columns))
        assert static_matrix.shape[1] == expected_num_cols, (
            f"Static Data Tabular Dataframe Should have {expected_num_cols}"
            f"Columns but has {static_matrix.shape[1]}!"
        )
        split = f.parts[-5]
        shard_num = f.parts[-4]
        med_shard_fp = (Path(cfg.input_dir) / split / shard_num).with_suffix(".parquet")
        expected_num_rows = (
            get_unique_time_events_df(get_events_df(pl.scan_parquet(med_shard_fp), feature_columns))
            .collect()
            .shape[0]
        )
        assert static_matrix.shape[0] == expected_num_rows, (
            f"Static Data matrix Should have {expected_num_rows} rows but has {static_matrix.shape[0]}!"
        )
    allowed_codes = cfg.tabularization._resolved_codes
    num_allowed_codes = len(allowed_codes)
    feature_columns = get_feature_columns(cfg.tabularization.filtered_code_metadata_fp)
    assert num_allowed_codes == len(feature_columns), (
        f"Should have {len(feature_columns)} codes but has {num_allowed_codes}"
    )

    # Step 3: Run the time series tabularization script
    tabularize_config = {
        **shared_config,
        "tabularization.min_code_inclusion_count": 1,
        "tabularization.window_sizes": "[30d,365d,full]",
        "tabularization.aggs": AGGS,
    }

    stderr, stdout = run_command(
        "meds-tab-tabularize-time-series",
        ["--multirun", 'worker="range(0,1)"', "hydra/launcher=joblib"],
        tabularize_config,
        "tabularization",
    )

    # confirm summary files exist:
    output_files = list_subdir_files(str(output_dir.resolve()), "npz")
    actual_files = [
        get_shard_prefix(output_dir, each) + ".npz" for each in output_files if "none/static" not in str(each)
    ]
    assert len(actual_files) > 0
    for f in output_files:
        ts_matrix = load_matrix(f)
        assert ts_matrix.shape[0] > 0, "Time-Series Tabular Dataframe Should not be Empty!"
        expected_num_cols = len(get_feature_names(f"{f.parent.stem}/{f.stem}", feature_columns))
        assert ts_matrix.shape[1] == expected_num_cols, (
            f"Time-Series Tabular Dataframe Should have {expected_num_cols}"
            f"Columns but has {ts_matrix.shape[1]}!"
        )
        split = f.parts[-5]
        shard_num = f.parts[-4]
        med_shard_fp = (Path(cfg.input_dir) / split / shard_num).with_suffix(".parquet")
        expected_num_rows = (
            get_unique_time_events_df(get_events_df(pl.scan_parquet(med_shard_fp), feature_columns))
            .collect()
            .shape[0]
        )
        assert ts_matrix.shape[0] == expected_num_rows, (
            f"Time-Series Data matrix Should have {expected_num_rows} rows but has {ts_matrix.shape[0]}!"
        )
    output_files = list_subdir_files(str(Path(cfg.output_tabularized_dir).resolve()), "npz")
    for split in split_json:
        for window in cfg.tabularization.window_sizes:
            for agg in cfg.tabularization.aggs:
                if agg.startswith("static"):
                    if window != cfg.tabularization.window_sizes[0]:
                        continue
                    expected_fp = Path(cfg.output_tabularized_dir) / split / "none" / f"{agg}.npz"
                else:
                    expected_fp = Path(cfg.output_tabularized_dir) / split / window / f"{agg}.npz"
                assert expected_fp in output_files, f"Missing {expected_fp}"
    expected_num_time_tabs = (
        NUM_SHARDS * len(cfg.tabularization.window_sizes) * (len(cfg.tabularization.aggs) - 2)
    )
    expected_num_static_tabs = NUM_SHARDS * 2
    assert len(list_subdir_files(cfg.output_dir, "npz")) == expected_num_time_tabs + expected_num_static_tabs

    # Step 4: Train models on the tabularized data, read from its default location with the labels.
    run_command("generate-subsets", ["[30d]"], {}, "generate-subsets window_sizes")
    _, stdout_agg = run_command(
        "generate-subsets", ["[static/present,static/mean]"], {}, "generate-subsets aggs"
    )

    models = [
        "xgboost",
        "lightgbm",
        "knn_classifier",
        "logistic_regression",
        "random_forest_classifier",
        "sgd_classifier",
    ]
    if medsboost.is_available():  # compiled library (source installs with a C++17 compiler and OpenMP)
        models.insert(2, "medsboost")
    for model in models:
        model_config = {
            **shared_config,
            "tabularization.min_code_inclusion_count": 1,
            "tabularization.window_sizes": "[30d,365d,full]",
            "tabularization.aggs": AGGS,
            "task_name": "test_task",
            "output_model_dir": str(output_model_dir.resolve()),
            "model_launcher": model,
            "path.model_file_stem": model,
            "hydra.sweeper.n_trials": 3,
            "delete_below_top_k": 2,
            "data_loading_params.keep_data_in_memory": True,
        }
        if model == "medsboost":
            model_config["model_launcher.model.save_stats"] = True
        overrides = [f"tabularization.aggs={stdout_agg.strip()}"]
        if model == "logistic_regression":  # scaled, as MEDS-DEV's meds_tab/lr runs it
            overrides.append(
                "model_launcher/data_processing_params/normalization@data_processing_params.normalization="
                "max_abs_scaler"
            )
        if model == "autogluon":
            script = "meds-tab-autogluon"
        else:
            script = "meds-tab-model"
            overrides = ["--multirun", *overrides]

        stderr, stdout = run_command(script, overrides, model_config, f"launch_model_{model}")
        assert "Performance of best model:" in stdout, f"Model {model} failed!\n{stderr}\n{stdout}"
        if model in ("xgboost", "lightgbm", "medsboost"):
            ext = "json" if model == "xgboost" else "txt"
            assert len(glob.glob(str(output_model_dir / f"*/sweep_results/**/*.{ext}"))) == 2
            assert len(glob.glob(str(output_model_dir / f"*/best_trial/*.{ext}"))) == 1

            time_output_dir = next(output_model_dir.iterdir())
            assert (time_output_dir / "best_trial/held_out_predictions.parquet").exists()
            assert (time_output_dir / "best_trial/tuning_predictions.parquet").exists()
            assert (time_output_dir / "sweep_results_summary.parquet").exists()
            validate_binary_classification_schema(
                pl.read_parquet(time_output_dir / "best_trial/held_out_predictions.parquet")
            )
            if model == "medsboost":
                # Feature importances of the best trial, named as the usage guide shows.
                best = time_output_dir / "best_trial"
                assert (best / "medsboost.txt").read_text().startswith("medsboost 2")  # save_stats
                trained = medsboost.MedsBoost.load(best / "medsboost.txt")
                trial = OmegaConf.load(best / "config.log")
                names = matrix_column_names(
                    TabularDataset(trial, "train"), trial.model_launcher.get("min_column_nnz", 0)
                )
                gain = trained.feature_importance("gain")
                assert len(names) == len(gain) == len(trained.feature_importance("split"))
                assert len(set(names)) == len(names)  # (gains are 0 here: too few rows to split)
                # SHAP values of the held-out rows, as the usage guide shows: they add up to the raw scores.
                X, _ = TabularDataset(trial, "held_out").get_data()
                values, columns, expected = trained.shap_values(X)
                assert values.shape == (X.shape[0], len(columns))
                assert np.allclose(values.sum(1) + expected, trained.predict_raw(X), rtol=0, atol=1e-9)
        else:
            assert len(glob.glob(str(output_model_dir / "*/sweep_results/**/*.pkl"))) == 2
            assert len(glob.glob(str(output_model_dir / "*/best_trial/*.pkl"))) == 1
            # scikit-learn models write their predictions too (since 0.7.5).
            best = next(output_model_dir.iterdir()) / "best_trial"
            for split in ("held_out", "tuning"):
                validate_binary_classification_schema(pl.read_parquet(best / f"{split}_predictions.parquet"))
            if model == "logistic_regression":
                info = json.loads((best / "training_info.json").read_text())
                assert set(info) == {"n_iter", "max_iter", "converged"}
                # The scaler is fitted on the training split only, and every split is scaled with it.
                setup_globals()  # the resolvers (e.g. `now`) the trial's config uses
                trial = OmegaConf.load(best / "config.log")
                launcher = hydra.utils.instantiate(trial.model_launcher)
                held_out = TabularDataset(launcher.cfg, "held_out")
                train = TabularDataset(launcher.cfg, "train")
                assert train.scaler is held_out.scaler
                train_raw = sp.vstack(
                    [train._get_shard_by_index(i)[0] for i in range(len(train._data_shards))]
                )
                expected = np.abs(train_raw.toarray()).max(axis=0)
                assert np.allclose(held_out.scaler.max_abs_, expected)
        shutil.rmtree(output_model_dir)

    for model in [
        "xgboost",
        "sgd_classifier",
    ]:
        model_config = {
            **shared_config,
            "tabularization.min_code_inclusion_count": 1,
            "tabularization.window_sizes": "[30d,365d,full]",
            "tabularization.aggs": AGGS,
            "task_name": "test_task",
            "output_model_dir": str(output_model_dir.resolve()),
            "model_launcher": model,
            "path.model_file_stem": model,
            "hydra.sweeper.n_trials": 3,
            "delete_below_top_k": 2,
            "data_loading_params.keep_data_in_memory": False,
        }
        overrides = [f"tabularization.aggs={stdout_agg.strip()}"]
        if model == "autogluon":
            script = "meds-tab-autogluon"
        else:
            script = "meds-tab-model"
            overrides = ["--multirun", *overrides]

        stderr, stdout = run_command(script, overrides, model_config, f"launch_model_{model}")
        assert "Performance of best model:" in stdout, f"Model {model} failed!\n{stderr}\n{stdout}"
        if model == "xgboost":
            assert len(glob.glob(str(output_model_dir / "*/sweep_results/**/*.json"))) == 2
            assert len(glob.glob(str(output_model_dir / "*/best_trial/*.json"))) == 1

            time_output_dir = next(output_model_dir.iterdir())
            assert (time_output_dir / "best_trial/held_out_predictions.parquet").exists()
            assert (time_output_dir / "best_trial/tuning_predictions.parquet").exists()
            assert (time_output_dir / "sweep_results_summary.parquet").exists()
            validate_binary_classification_schema(
                pl.read_parquet(time_output_dir / "best_trial/held_out_predictions.parquet")
            )
        else:
            assert len(glob.glob(str(output_model_dir / "*/sweep_results/**/*.pkl"))) == 2
            assert len(glob.glob(str(output_model_dir / "*/best_trial/*.pkl"))) == 1

        shutil.rmtree(output_model_dir)
