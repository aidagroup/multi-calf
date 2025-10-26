import inspect
import os
import sys
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import mlflow
import numpy as np
from stable_baselines3.common.logger import (
    INFO,
    HumanOutputFormat,
    KVWriter,
    Logger,
)


class MLflowOutputFormat(KVWriter):
    """
    Dumps key/value pairs into MLflow's numeric format.
    """

    def write(
        self,
        key_values: Dict[str, Any],
        key_excluded: Dict[str, Union[str, Tuple[str, ...]]],
        step: int = 0,
    ) -> None:
        for (key, value), (_, excluded) in zip(
            sorted(key_values.items()), sorted(key_excluded.items())
        ):
            if excluded is not None and "mlflow" in excluded:
                continue

            if isinstance(value, np.ScalarType):
                if not isinstance(value, str):
                    mlflow.log_metric(key, value, step)


class SilentLogger(Logger):
    def __init__(
        self,
        folder: Optional[str] = None,
        output_formats: Optional[List[KVWriter]] = None,
    ):
        self.name_to_value = defaultdict(
            float
        )  # Preserve the original Logger attributes
        self.name_to_count = defaultdict(int)
        self.name_to_excluded = defaultdict(
            lambda: None
        )  # Use a dictionary for exclusions
        self.level = INFO
        self.folder = folder
        self.output_formats = output_formats or []

        if folder is not None:
            os.makedirs(folder, exist_ok=True)
            # Suppress the "Logging to ..." print here


def create_logger():
    # print("DEBUG: creating logger ...")
    logger = SilentLogger(
        folder=None,
        output_formats=[HumanOutputFormat(sys.stdout), MLflowOutputFormat()],
    )
    return logger


def mlflow_monitoring(subfix=""):
    def inner1(func):
        def inner2(*args, **kwargs):
            experiment_name = os.path.basename(inspect.stack()[1].filename).split(".")[
                0
            ]
            if subfix:
                experiment_name += "_" + subfix
            run_name = datetime.now().strftime("%Y-%m-%d %H-%M-%S")

            if len(args) == 1 and hasattr(args[0], "notrain") and args[0].notrain:
                return func(*args, **kwargs, use_mlflow=True)
            else:
                if mlflow.active_run() is not None:
                    # print("There is an active run.")
                    pass
                else:
                    pass
                    # print("No active run.")

                if mlflow.get_experiment_by_name(experiment_name) is None:
                    mlflow.create_experiment(experiment_name)

                mlflow.set_experiment(experiment_name)

                # print("run_name:", run_name)
                with mlflow.start_run(run_name=run_name):
                    # log param
                    for key in kwargs:
                        if "hyperparams" in key and isinstance(kwargs[key], dict):
                            [mlflow.log_param(k, v) for k, v in kwargs[key].items()]

                    if len(args):
                        args_dict = vars(args[0])
                        [mlflow.log_param(k, args_dict[k]) for k in args_dict]

                    return func(*args, **kwargs, use_mlflow=True)

        return inner2

    return inner1
