import logging
from dataclasses import dataclass
from typing import Optional

import optuna
from hydra.core.config_store import ConfigStore
from hydra_plugins.hydra_optuna_sweeper.config import OptunaSweeperConf
from hydra_plugins.hydra_optuna_sweeper.optuna_sweeper import OptunaSweeper

log = logging.getLogger(__name__)


class PatientOptunaSweeper(OptunaSweeper):
    """The Optuna sweeper, stopped once the best value has not improved by more than ``min_delta`` for
    ``patience`` trials."""

    def __init__(self, patience: Optional[int] = None, min_delta: float = 0.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.patience, self.min_delta = patience, min_delta

    def sweep(self, arguments: list[str]) -> None:
        impl = self.sweeper
        if not self.patience:
            return impl.sweep(arguments)
        impl.storage = impl.storage or optuna.storages.InMemoryStorage()
        impl.study_name = impl.study_name or "meds-tab"
        n_trials, done = impl.n_trials, 0
        while done < n_trials:
            impl.n_trials = min(impl.n_jobs, n_trials - done)
            impl.sweep(arguments)
            done += impl.n_trials
            study = optuna.load_study(study_name=impl.study_name, storage=impl.storage)
            sign = 1 if study.direction == optuna.study.StudyDirection.MAXIMIZE else -1
            best, last, i = None, 0, -1
            for i, t in enumerate(t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE):
                if best is None or sign * (t.value - best) > self.min_delta:
                    best, last = t.value, i
            if i - last >= self.patience:
                log.info(f"Stopping after {done} trials: no improvement for {i - last}")
                return


@dataclass
class PatientOptunaSweeperConf(OptunaSweeperConf):
    _target_: str = "hydra_plugins.meds_tab_sweeper.PatientOptunaSweeper"
    patience: Optional[int] = None
    min_delta: float = 0.0


ConfigStore.instance().store(group="hydra/sweeper", name="optuna_patience", node=PatientOptunaSweeperConf)
