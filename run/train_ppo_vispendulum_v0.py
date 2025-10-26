import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import matplotlib
import mlflow
import numpy as np
import torch
import tyro
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecFrameStack,
    VecNormalize,
    VecTransposeImage,
)

from src import run_path
from src.envs.visual_pendulum import VisualPendulum
from src.model import CustomCNN
from src.utils.mlflow import MlflowConfig, create_mlflow_logger, mlflow_monitoring
from src.wrapper.common_wrapper import ResizeObservation


@dataclass
class ExperimentConfig:
    seed: int = 42
    """Random seed for reproducibility"""

    # Environment configuration
    env_id: Literal[
        "VisualPendulumClassicReward-v0",
        "VisualPendulumUpswingReward-v0",
    ] = "VisualPendulumClassicReward-v0"
    """Environment ID to use"""
    n_envs: int = 8
    """Number of parallel environments to run"""
    single_thread: bool = False
    """Use DummyVecEnv for single-threaded environment"""
    normalize: bool = True
    """Enable reward normalization"""
    n_frames_stack: int = 4
    """Number of frames to stack"""
    console: bool = True
    """Disable GUI backends (use Agg) for console-only runs"""

    # Training parameters
    total_timesteps: int = 300_000
    """Total number of timesteps for training"""
    learning_rate: float = 4e-4
    """Learning rate for the optimizer"""
    n_steps: int = 1000
    """Number of steps to run for each environment per update"""
    batch_size: int = 500
    """Minibatch size for training"""
    gamma: float = 0.99
    """Discount factor for rewards"""
    gae_lambda: float = 0.9
    """Factor for trade-off of bias vs variance in GAE"""
    clip_range: float = 0.2
    """Clipping parameter for PPO"""
    use_sde: bool = False
    """Whether to use State Dependent Exploration"""
    sde_sample_freq: int = -1
    """Sample frequency for SDE"""
    save_model_every_steps: int = 1000
    """Save model checkpoint every N steps"""
    device: str = "cuda:0"
    """Device to use for training"""

    # Logging and artifacts
    mlflow: MlflowConfig = field(
        default_factory=lambda: MlflowConfig(
            experiment_name=Path(__file__).stem,
        )
    )
    """MLflow configuration for experiment tracking"""
    local_artifacts_path: Path = run_path / "artifacts"
    """Path to store artifacts locally for not searching in mlflow"""


@mlflow_monitoring()
def main(config: ExperimentConfig):
    # Set random seeds for reproducibility
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    try:
        if config.console or not os.environ.get("DISPLAY"):
            matplotlib.use("Agg")
        else:
            matplotlib.use("TkAgg")
    except Exception:
        matplotlib.use("Agg")

    monitor_dir = Path(mlflow.get_artifact_uri()[len("file://") :]) / "monitor"
    monitor_dir.mkdir(parents=True, exist_ok=True)

    # Function to create the base environment
    def make_env(seed):
        def _init():
            if config.env_id == "VisualPendulumClassicReward-v0":
                env = VisualPendulum(
                    render_mode="rgb_array",
                    screen_dim=500,
                    costs_coefs=(1.0, 0.1, 0.001),
                )
            elif config.env_id == "VisualPendulumUpswingReward-v0":
                env = VisualPendulum(
                    render_mode="rgb_array",
                    screen_dim=500,
                    costs_coefs=(2.0, 0.01, 0.00001),
                )
            env = TimeLimit(env, max_episode_steps=1024)
            env = ResizeObservation(env, (64, 64))
            env = Monitor(env, filename=str(monitor_dir / f"monitor_{seed}.csv"))
            return env

        return _init

    if config.n_envs == 1:
        env = DummyVecEnv([make_env(config.seed)])
    else:
        env = SubprocVecEnv([make_env(config.seed + i) for i in range(config.n_envs)])

    env = VecFrameStack(env, n_stack=config.n_frames_stack)
    env = VecTransposeImage(env)
    if config.normalize:
        env = VecNormalize(env, norm_obs=False, norm_reward=True)

    model = PPO(
        "CnnPolicy",
        env,
        policy_kwargs=dict(
            features_extractor_class=CustomCNN,
            features_extractor_kwargs=dict(
                features_dim=256, num_frames=config.n_frames_stack
            ),
        ),
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        seed=config.seed,
        use_sde=config.use_sde,
        sde_sample_freq=config.sde_sample_freq,
        verbose=1,
        device=config.device,
    )
    model.set_logger(create_mlflow_logger())
    local_artifacts_path = (
        config.local_artifacts_path
        / f"ppo_vispendulum_v0_{config.env_id}_{config.seed}"
    )
    mlflow_checkpoint_callback = CheckpointCallback(
        save_freq=config.save_model_every_steps,
        save_path=local_artifacts_path,
        name_prefix="ppo",
    )

    local_checkpoint_callback = CheckpointCallback(
        save_freq=config.save_model_every_steps,
        save_path=config.local_artifacts_path
        / f"ppo_vispendulum_v0_{config.env_id}_{config.seed}",
        name_prefix=f"ppo",
    )

    callback = CallbackList(
        [
            local_checkpoint_callback,
            mlflow_checkpoint_callback,
        ]
    )
    model.learn(total_timesteps=config.total_timesteps, callback=callback)
    if config.normalize:
        env.save(local_artifacts_path / "vecnormalize_stats.pkl")
        mlflow.log_artifact(
            local_artifacts_path / "vecnormalize_stats.pkl",
        )

    env.close()


if __name__ == "__main__":
    config = tyro.cli(ExperimentConfig)
    main(config)
