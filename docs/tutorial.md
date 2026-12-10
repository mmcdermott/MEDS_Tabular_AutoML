# Tutorial: MEDS-DEV tasks on MIMIC-IV

This tutorial trains MEDS-Tab models on three tasks from [MEDS-DEV](https://github.com/Medical-Event-Data-Standard/MEDS-DEV), the MEDS benchmark, and scores them with MEDS-DEV's evaluation. MEDS-DEV builds the dataset and extracts the task labels; MEDS-Tab tabularizes and trains.

It runs on the open [MIMIC-IV demo](https://physionet.org/content/mimic-iv-demo/) (100 patients, no credentials needed) in about three minutes, most of it building the dataset. The same commands run on the full MIMIC-IV, or on any MEDS dataset MEDS-DEV supports.

The three tasks are:

- `mortality/in_icu/first_24h`: does the patient die in the ICU, predicted 24 hours after ICU admission;
- `abnormal_lab/vital/hypotension/first_24h`: does the patient have a low mean arterial pressure in the next 24 hours, predicted 24 hours after hospital admission;
- `abnormal_lab/cbc/leukocytosis/first_24h`: does the patient have a high white blood cell count in the next 24 hours, predicted 24 hours after hospital admission.

!!! tip "Pick your own tasks"

    These three are only examples, chosen because they are quick to extract on the demo. **Any MEDS-DEV task that supports your dataset works the same way**: put its name in the `TASKS` list below and nothing else changes. MEDS-DEV defines more than 150 tasks for MIMIC-IV (168 at the time of writing), across mortality, readmission, length of stay, ICU transfer, abnormal labs, new diagnoses and disease progression. [Step 3](#3-extract-the-task-labels) shows how to list them.

!!! note "Platform"

    MEDS-DEV's `meds-dev-dataset` and `meds-dev-task` helpers run on Linux and macOS. On Windows, run this tutorial in WSL.

## 1. Install

```console
python -m venv .venv
source .venv/bin/activate
pip install "meds-tab>=0.7.5" "MEDS-DEV @ git+https://github.com/Medical-Event-Data-Standard/MEDS-DEV.git"
```

MEDS-DEV is installed from GitHub because its latest PyPI release (0.2.0) ships only 8 of its tasks. Both packages install in one environment. `meds-dev-dataset` installs the dataset's own extraction pipeline in a temporary environment of its own.

```console
ROOT=$PWD/meds_tab_tutorial   # everything below is written here
MEDS_DIR=$ROOT/mimic_iv_demo  # the MEDS dataset
TASKS=(
    "mortality/in_icu/first_24h"
    "abnormal_lab/vital/hypotension/first_24h"
    "abnormal_lab/cbc/leukocytosis/first_24h"
)
```

## 2. Build the dataset

```console
meds-dev-dataset dataset=MIMIC-IV demo=True "output_dir=$MEDS_DIR"
```

This downloads the MIMIC-IV demo from PhysioNet and converts it to MEDS with [MIMIC_IV_MEDS](https://github.com/mmcdermott/MIMIC_IV_MEDS). The data are in `$MEDS_DIR/data/{train,tuning,held_out}/` and the splits in `$MEDS_DIR/metadata/subject_splits.parquet`, as MEDS-Tab expects.

For the full MIMIC-IV, drop `demo=True`; it needs credentialed [PhysioNet](https://physionet.org/content/mimiciv/) access. If you already have a MEDS dataset, skip this step and point `$MEDS_DIR` at it.

## 3. Extract the task labels

Each MEDS-DEV task lists the datasets it supports. To list every task that supports MIMIC-IV:

```console
python -c '
from MEDS_DEV.tasks import TASKS
for name, task in sorted(TASKS.items()):
    if "MIMIC-IV" in (task["metadata"].supported_datasets or []):
        print(name)
'
```

The task definitions, with a description of each task, are in [`src/MEDS_DEV/tasks/`](https://github.com/Medical-Event-Data-Standard/MEDS-DEV/tree/main/src/MEDS_DEV/tasks) of the MEDS-DEV repository. Put the ones you want in `TASKS`, then extract their labels:

```console
for TASK in "${TASKS[@]}"; do
    meds-dev-task "task=$TASK" dataset=MIMIC-IV "dataset_dir=$MEDS_DIR" "output_dir=$ROOT/labels/$TASK"
done
```

`meds-dev-task` runs the task's ACES configuration with MIMIC-IV's predicates. The labels are laid out like the data, one file per data shard (`$ROOT/labels/$TASK/<split>/<shard>.parquet`), with columns `subject_id`, `prediction_time` and `boolean_value`. That is the `input_label_dir` MEDS-Tab reads.

On the demo, the tasks are small:

| Task                                       | Labels (positive) | Held-out labels (positive) |
| ------------------------------------------ | ----------------- | -------------------------- |
| `mortality/in_icu/first_24h`               | 74 (9)            | 6 (0)                      |
| `abnormal_lab/vital/hypotension/first_24h` | 27 (11)           | 2 (0)                      |
| `abnormal_lab/cbc/leukocytosis/first_24h`  | 28 (10)           | 3 (1)                      |

## 4. Tabularize and train

For each task, MEDS-Tab describes the codes, computes the features at each label's prediction time, and tunes a model:

```console
for TASK in "${TASKS[@]}"; do
    OUTPUT_DIR=$ROOT/meds_tab/$TASK
    LABELS_DIR=$ROOT/labels/$TASK
    MODEL_DIR=$ROOT/models/$TASK

    meds-tab-describe "input_dir=$MEDS_DIR/data" "output_dir=$OUTPUT_DIR"
    meds-tab-tabularize "input_dir=$MEDS_DIR/data" "output_dir=$OUTPUT_DIR" "input_label_dir=$LABELS_DIR"
    meds-tab-model --multirun "input_dir=$MEDS_DIR/data" "output_dir=$OUTPUT_DIR" \
        "input_label_dir=$LABELS_DIR" "output_model_dir=$MODEL_DIR" "task_name=$TASK" \
        "hydra.sweeper.n_trials=5"
done
```

- Use one `output_dir` per task: the tabularized features depend on the task's prediction times.
- `meds-tab-tabularize` uses the default windows (`2h`, `12h`, `1d`, `7d`, `30d`, full history) and aggregations (`static/present`, `code/count`, `code/recency`, `value/sum`, `value/min`, `value/max`). Set `tabularization.window_sizes` and `tabularization.aggs` on both `meds-tab-tabularize` and `meds-tab-model` to change them.
- `meds-tab-model` sweeps the hyperparameters of `medsboost`, MEDS-Tab's gradient-boosted trees. Five trials suit the demo; on the full dataset, raise `hydra.sweeper.n_trials` (and set `hydra.sweeper.patience` to stop once the tuning score stops improving). Pick another model with `model_launcher=xgboost`, `lightgbm`, ... (see the [Usage Guide](usage_guide.md)).
- On the full MIMIC-IV, set `hydra.sweeper.n_jobs=<k>` to run `k` trials in parallel; the [Usage Guide](usage_guide.md) covers threads and memory.

Each sweep writes a timestamped directory under `$MODEL_DIR`:

```text
$MODEL_DIR/<timestamp>/
├── best_trial/
│   ├── performance.log              # tuning and held-out AUROC of the best trial
│   ├── tuning_predictions.parquet
│   ├── held_out_predictions.parquet
│   └── ...                          # the model and its config
├── sweep_results/                   # one directory per trial
└── sweep_results_summary.parquet
```

## 5. Evaluate with MEDS-DEV

The prediction files have the MEDS prediction columns (`subject_id`, `prediction_time`, `boolean_value`, `predicted_boolean_value`, `predicted_boolean_probability`), so MEDS-DEV's evaluation reads them as they are:

```console
for TASK in "${TASKS[@]}"; do
    BEST=$(ls -td "$ROOT/models/$TASK"/*/ | head -n 1)/best_trial
    mkdir -p "$ROOT/predictions/$TASK"
    cp "$BEST/held_out_predictions.parquet" "$ROOT/predictions/$TASK/predictions.parquet"
    meds-dev-evaluation "predictions_dir=$ROOT/predictions/$TASK" "output_dir=$ROOT/evaluation/$TASK"
done
```

`$ROOT/evaluation/$TASK/results.json` holds the AUROC, average precision, F1, accuracy and calibration error, with samples and with subjects weighted equally.

!!! warning "Demo scores"

    The demo's held-out split has only a few labels per task. Only leukocytosis has both classes in it, so it is the only task with a held-out AUROC; for the other two it is undefined (`NaN` in `results.json`, `0.0` in `performance.log`). With 3 held-out labels, even that AUROC says nothing about the model: the demo checks that the pipeline runs. Train on the full MIMIC-IV for meaningful scores.

## Next steps

- Run more MEDS-DEV tasks: any of the 150+ MIMIC-IV tasks listed in [step 3](#3-extract-the-task-labels), or of the tasks supporting your own dataset; only the `TASKS` list changes. Expect few or no labels for many of them on the demo's 100 patients: use the full MIMIC-IV for those.
- To submit results to MEDS-DEV, use its `meds-dev-model` helper with the MEDS-Tab model it defines, and package the evaluation with `meds-dev-pack-result` (see the [MEDS-DEV README](https://github.com/Medical-Event-Data-Standard/MEDS-DEV)).
- Write your own task: an ACES configuration gives labels in the same format (see the [ACES documentation](https://eventstreamaces.readthedocs.io/)).
- Versions up to 0.7.3 shipped a `MIMICIV_TUTORIAL/` directory with its own task definitions and a `task_tabularize_meds.sh` script; see the [0.7.3 tree](https://github.com/mmcdermott/MEDS_Tabular_AutoML/tree/0.7.3/MIMICIV_TUTORIAL) if you need them.
