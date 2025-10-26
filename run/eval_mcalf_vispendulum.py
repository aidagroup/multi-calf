"""Evaluate Multi-CALF on visual pendulum environments with MLflow logging."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, List, Literal, Optional, Sequence, Union

import gymnasium as gym
import mlflow
import numpy as np
import torch
import tyro
from loguru import logger
from stable_baselines3 import PPO, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecFrameStack,
    VecNormalize,
    VecTransposeImage,
)

from src import run_path
from src.utils.mlflow import MlflowConfig, mlflow_monitoring
from src.wrapper.multicalf_vispendulum import MultiCALFWrapper

# Ensure software rendering for MuJoCo-based environments when needed.
os.environ.setdefault("MUJOCO_GL", "osmesa")

EnvId = Literal[
    "VisualPendulumClassicReward-v0",
    "VisualPendulumUpswingReward-v0",
]


def _auto_locate_vecnormalize(model_path: Path) -> Optional[Path]:
    """Try common locations near the checkpoint for VecNormalize statistics."""
    candidates = [
        model_path.with_suffix("").with_name("vecnormalize_stats.pkl"),
        model_path.parent / "vecnormalize_stats.pkl",
        model_path.parent.parent / "vecnormalize_stats.pkl",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _make_env_factory(
    env_id: EnvId,
    seed: int,
    monitor_dir: Path,
    rank: int,
) -> callable:
    """Create a thunk for (Subproc|Dummy)VecEnv construction."""

    def _init():
        env = gym.make(env_id)
        monitor_path = monitor_dir / f"env_{rank:03d}.csv"
        env = Monitor(env, filename=str(monitor_path))
        try:
            env.reset(seed=seed + rank)
        except TypeError:
            # Older gymnasium versions may not support seed kwarg in reset.
            env.reset()
        return env

    return _init


def _build_vec_env(config: "EvalConfig") -> VecEnv:
    """Construct a vectorized environment matching training preprocessing."""
    monitor_dir = config.output_dir / "monitor"
    monitor_dir.mkdir(parents=True, exist_ok=True)

    env_fns = [
        _make_env_factory(config.env_id, config.seed, monitor_dir, idx)
        for idx in range(config.n_envs)
    ]
    if config.n_envs == 1:
        vec_env: VecEnv = DummyVecEnv(env_fns)  # type: ignore[assignment]
    else:
        vec_env = SubprocVecEnv(env_fns)

    vec_env = VecFrameStack(vec_env, n_stack=config.n_frames_stack)
    vec_env = VecTransposeImage(vec_env)

    if config.apply_vecnormalize:
        stats_path = (
            config.vecnormalize_path
            if config.vecnormalize_path is not None
            else _auto_locate_vecnormalize(config.base_model)
        )
        if stats_path is None:
            raise FileNotFoundError(
                "VecNormalize requested but statistics file not found. "
                "Provide --vecnormalize-path or place vecnormalize_stats.pkl near the checkpoint."
            )
        vec_env = VecNormalize.load(str(stats_path), vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        logger.info("Loaded VecNormalize statistics from {}", stats_path)

    return vec_env


def _ordered_model_classes(model_path: Path) -> Sequence[type[BaseAlgorithm]]:
    """Prioritize candidate SB3 algorithms based on filename hints."""
    lower_name = model_path.name.lower()
    ordered: List[type[BaseAlgorithm]] = []
    if "ppo" in lower_name:
        ordered.append(PPO)
    if "td3" in lower_name:
        ordered.append(TD3)
    for candidate in (PPO, TD3):
        if candidate not in ordered:
            ordered.append(candidate)
    return ordered


def _load_model(
    model_path: Path,
    env: VecEnv,
    device: str,
    seed: int,
) -> Union[PPO, TD3]:
    """Load an SB3 model, trying plausible algorithms based on the filename."""
    errors: List[str] = []
    for algo_cls in _ordered_model_classes(model_path):
        try:
            model = algo_cls.load(
                str(model_path),
                env=env,
                device=device,
                seed=seed,
            )
            logger.info("Loaded {} model from {}", algo_cls.__name__, model_path)
            return model
        except Exception as err:  # pragma: no cover - load fallback
            errors.append(f"{algo_cls.__name__}: {err}")
    raise RuntimeError(
        f"Failed to load SB3 checkpoint at {model_path}. Tried: {', '.join(errors)}"
    )


@dataclass
class MultiCALFArgs:
    calf_change_rate: Annotated[float, tyro.conf.arg(name="calf-change-rate")] = 0.01
    relaxprob_init: Annotated[float, tyro.conf.arg(name="relaxprob-init")] = 0.5
    relaxprob_factor: Annotated[float, tyro.conf.arg(name="relaxprob-factor")] = 1.0


@dataclass
class EvalConfig:
    base_model: Annotated[Path, tyro.conf.arg(name="base-model")]
    alt_model: Annotated[Path, tyro.conf.arg(name="alt-model")]
    perturb_factor: float = 0.02

    seed: int = 42
    n_steps: int = 5_000
    n_envs: int = 4
    deterministic: bool = True

    env_id: EnvId = "VisualPendulumClassicReward-v0"
    device: str = "cuda:0"
    n_frames_stack: int = 4
    apply_vecnormalize: bool = False
    vecnormalize_path: Optional[Path] = None

    output_dir: Path = run_path / "artifacts" / "mcalf_vispendulum_eval"
    mcalf: MultiCALFArgs = field(default_factory=MultiCALFArgs)

    mlflow: MlflowConfig = field(
        default_factory=lambda: MlflowConfig(
            experiment_name=Path(__file__).stem,
        )
    )


def _validate_paths(config: EvalConfig) -> None:
    if not config.base_model.exists():
        raise FileNotFoundError(f"Base model checkpoint not found: {config.base_model}")
    if not config.alt_model.exists():
        raise FileNotFoundError(
            f"Alternative model checkpoint not found: {config.alt_model}"
        )
    if config.vecnormalize_path is not None and not config.vecnormalize_path.exists():
        raise FileNotFoundError(
            f"VecNormalize statistics not found: {config.vecnormalize_path}"
        )


def _log_static_params(config: EvalConfig) -> None:
    """Log key configuration values that are useful for debugging."""
    mlflow.log_param("base_model_path", str(config.base_model))
    mlflow.log_param("alt_model_path", str(config.alt_model))
    mlflow.log_param("env_id", config.env_id)
    mlflow.log_param("n_envs", config.n_envs)
    mlflow.log_param("deterministic_policy", config.deterministic)
    mlflow.log_param("n_steps", config.n_steps)
    mlflow.log_param("device", config.device)
    mlflow.log_param("calf_change_rate", config.mcalf.calf_change_rate)
    mlflow.log_param("relaxprob_init", config.mcalf.relaxprob_init)
    mlflow.log_param("relaxprob_factor", config.mcalf.relaxprob_factor)
    if config.vecnormalize_path is not None:
        mlflow.log_param("vecnormalize_path", str(config.vecnormalize_path))


def _extract_relaxprob(info: Union[List[dict], dict]) -> float:
    """Safely pull the relaxprob value from a VecEnv info structure."""
    if isinstance(info, list) and info:
        return float(info[0].get("calf.relaxprob", 0.0))
    if isinstance(info, dict):
        return float(info.get("calf.relaxprob", 0.0))
    return 0.0


@mlflow_monitoring()
def main(config: EvalConfig) -> None:
    logger.info(
        "Starting Multi-CALF visual pendulum evaluation | base={}, alt={}, env_id={}, seed={}",
        config.base_model,
        config.alt_model,
        config.env_id,
        config.seed,
    )
    _validate_paths(config)

    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    set_random_seed(config.seed)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    vec_env = _build_vec_env(config)

    base_model = _load_model(config.base_model, vec_env, config.device, config.seed)
    alt_model = _load_model(config.alt_model, vec_env, config.device, config.seed)

    for param in alt_model.policy.parameters():
        param.data += (
            torch.randn_like(param) * config.perturb_factor
        )  # Add Gaussian noise

    calf_env = MultiCALFWrapper(
        env=vec_env,
        model_base=base_model,
        model_alt=alt_model,
        calf_change_rate=config.mcalf.calf_change_rate,
        relaxprob_init=config.mcalf.relaxprob_init,
        relaxprob_factor=config.mcalf.relaxprob_factor,
        seed=config.seed,
    )

    obs = calf_env.reset()
    _log_static_params(config)

    n_envs = config.n_envs
    current_rewards = [0.0 for _ in range(n_envs)]
    current_lengths = [0 for _ in range(n_envs)]
    current_base_counts = [0 for _ in range(n_envs)]
    current_increase_counts = [0 for _ in range(n_envs)]

    total_rewards = [0.0 for _ in range(n_envs)]
    total_lengths = [0 for _ in range(n_envs)]
    total_base_counts = [0 for _ in range(n_envs)]
    total_increase_counts = [0 for _ in range(n_envs)]

    completed_episode_rewards: List[List[float]] = [[] for _ in range(n_envs)]
    completed_episode_lengths: List[List[int]] = [[] for _ in range(n_envs)]
    completed_episode_base_ratios: List[List[float]] = [[] for _ in range(n_envs)]
    completed_episode_increase_ratios: List[List[float]] = [[] for _ in range(n_envs)]
    episode_counts = [0 for _ in range(n_envs)]
    relaxprob_values: List[float] = []

    for step_idx in range(config.n_steps):
        actions, _ = base_model.predict(obs, deterministic=config.deterministic)
        obs, rewards, dones, infos = calf_env.step(actions)

        relaxprob_values.append(_extract_relaxprob(infos))

        for env_idx in range(n_envs):
            reward = float(rewards[env_idx])
            total_rewards[env_idx] += reward
            total_lengths[env_idx] += 1

            current_rewards[env_idx] += reward
            current_lengths[env_idx] += 1

            info_env = infos[env_idx] if isinstance(infos, list) else infos
            base_applied = int(bool(info_env.get("calf.base_action_applied", 0)))
            increase_happened = int(bool(info_env.get("calf.increase_happened", 0)))

            current_base_counts[env_idx] += base_applied
            current_increase_counts[env_idx] += increase_happened
            total_base_counts[env_idx] += base_applied
            total_increase_counts[env_idx] += increase_happened

            done = bool(dones[env_idx])
            if done:
                episode_counts[env_idx] += 1
                base_ratio = current_base_counts[env_idx] / max(
                    1, current_lengths[env_idx]
                )
                increase_ratio = current_increase_counts[env_idx] / max(
                    1, current_lengths[env_idx]
                )

                completed_episode_rewards[env_idx].append(current_rewards[env_idx])
                completed_episode_lengths[env_idx].append(current_lengths[env_idx])
                completed_episode_base_ratios[env_idx].append(base_ratio)
                completed_episode_increase_ratios[env_idx].append(increase_ratio)

                mlflow.log_metric(
                    f"env_{env_idx}/episode_reward",
                    current_rewards[env_idx],
                    step=episode_counts[env_idx],
                )
                mlflow.log_metric(
                    f"env_{env_idx}/episode_length",
                    current_lengths[env_idx],
                    step=episode_counts[env_idx],
                )
                mlflow.log_metric(
                    f"env_{env_idx}/episode_base_action_ratio",
                    base_ratio,
                    step=episode_counts[env_idx],
                )
                mlflow.log_metric(
                    f"env_{env_idx}/episode_value_increase_ratio",
                    increase_ratio,
                    step=episode_counts[env_idx],
                )

                current_rewards[env_idx] = 0.0
                current_lengths[env_idx] = 0
                current_base_counts[env_idx] = 0
                current_increase_counts[env_idx] = 0

        if (step_idx + 1) % 500 == 0 or step_idx + 1 == config.n_steps:
            logger.info(
                "Progress {}/{} steps | mean reward so far {:.3f}",
                step_idx + 1,
                config.n_steps,
                float(np.mean(total_rewards)) if total_rewards else 0.0,
            )

    per_env_summary = []
    base_action_ratios = []
    increase_ratios = []
    for env_idx in range(n_envs):
        total_steps = max(1, total_lengths[env_idx])
        base_ratio_total = total_base_counts[env_idx] / total_steps
        increase_ratio_total = total_increase_counts[env_idx] / total_steps

        mlflow.log_metric(
            f"env_{env_idx}/total_reward",
            total_rewards[env_idx],
        )
        mlflow.log_metric(
            f"env_{env_idx}/base_action_ratio_overall",
            base_ratio_total,
        )
        mlflow.log_metric(
            f"env_{env_idx}/increase_ratio_overall",
            increase_ratio_total,
        )

        base_action_ratios.append(base_ratio_total)
        increase_ratios.append(increase_ratio_total)

        env_summary = {
            "env_index": env_idx,
            "episodes_completed": len(completed_episode_rewards[env_idx]),
            "total_steps": total_lengths[env_idx],
            "total_reward": total_rewards[env_idx],
            "base_action_ratio": base_ratio_total,
            "value_increase_ratio": increase_ratio_total,
        }

        if completed_episode_rewards[env_idx]:
            env_summary["episode_reward_mean"] = float(
                np.mean(completed_episode_rewards[env_idx])
            )
            env_summary["episode_reward_std"] = float(
                np.std(completed_episode_rewards[env_idx])
            )
            env_summary["episode_length_mean"] = float(
                np.mean(completed_episode_lengths[env_idx])
            )

        if current_lengths[env_idx] > 0:
            env_summary["partial_episode"] = {
                "length": current_lengths[env_idx],
                "reward": current_rewards[env_idx],
                "base_action_ratio": current_base_counts[env_idx]
                / max(1, current_lengths[env_idx]),
                "value_increase_ratio": current_increase_counts[env_idx]
                / max(1, current_lengths[env_idx]),
            }

        per_env_summary.append(env_summary)

    overall = {
        "mean_total_reward": float(np.mean(total_rewards)) if total_rewards else 0.0,
        "std_total_reward": float(np.std(total_rewards)) if total_rewards else 0.0,
        "mean_base_action_ratio": (
            float(np.mean(base_action_ratios)) if base_action_ratios else 0.0
        ),
        "mean_value_increase_ratio": (
            float(np.mean(increase_ratios)) if increase_ratios else 0.0
        ),
    }

    mlflow.log_metric("mean_total_reward", overall["mean_total_reward"])
    mlflow.log_metric("std_total_reward", overall["std_total_reward"])
    mlflow.log_metric("mean_base_action_ratio", overall["mean_base_action_ratio"])
    mlflow.log_metric("mean_value_increase_ratio", overall["mean_value_increase_ratio"])

    if relaxprob_values:
        overall["final_relaxprob"] = float(relaxprob_values[-1])
        overall["mean_relaxprob"] = float(np.mean(relaxprob_values))
        overall["min_relaxprob"] = float(np.min(relaxprob_values))
        overall["max_relaxprob"] = float(np.max(relaxprob_values))

        mlflow.log_metric("final_relaxprob", overall["final_relaxprob"])
        mlflow.log_metric("mean_relaxprob", overall["mean_relaxprob"])
        mlflow.log_metric("min_relaxprob", overall["min_relaxprob"])
        mlflow.log_metric("max_relaxprob", overall["max_relaxprob"])

    summary = {
        "config": {
            "base_model": str(config.base_model),
            "alt_model": str(config.alt_model),
            "env_id": config.env_id,
            "n_envs": config.n_envs,
            "n_steps": config.n_steps,
            "deterministic": config.deterministic,
            "calf_change_rate": config.mcalf.calf_change_rate,
            "relaxprob_init": config.mcalf.relaxprob_init,
            "relaxprob_factor": config.mcalf.relaxprob_factor,
        },
        "per_env": per_env_summary,
        "overall": overall,
    }

    summary_path = config.output_dir / f"summary_seed{config.seed}.json"
    with summary_path.open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    mlflow.log_artifact(str(summary_path))
    logger.info("Saved summary to {}", summary_path)

    calf_env.close()


if __name__ == "__main__":
    main(tyro.cli(EvalConfig))
