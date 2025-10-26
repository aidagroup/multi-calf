"""Evaluate a PPO checkpoint on VisualPendulum environments.

CLI (tyro) arguments:
- `checkpoint_path`: path to SB3 PPO checkpoint `.zip`.
- `seed`: base seed for reproducibility.
- `n_steps`: max per-env steps to collect (stop earlier on done).
- `n_envs`: number of parallel envs (uses SubprocVecEnv always).
- `env_id`: one of the VisualPendulum variants (default Classic).
- `device`: torch device for model loading.
- `output_dir`: directory to store JSON outputs.
- `include_raw_obs`: include raw image frames in trajectory JSON.
- `include_state`: include normalized angle and angular velocity per step.
- `n_frames_stack`: number of frames to stack (default 4 to match train).
- `apply_vecnormalize`: whether to apply VecNormalize with loaded stats.
- `vecnormalize_path`: optional path to vecnormalize stats pkl; if not
  provided, attempts to locate near the checkpoint.
- `save_video`: record per-env rollout videos (stored under artifacts/videos).
- `video_fps`: target frames-per-second when saving videos (downsamples frames).
- `video_resolution`: render-side square resolution (defaults to 512) for the
  high-quality video env; must be divisible by 16 to avoid ffmpeg padding.

Outputs under `output_dir`:
- `rewards.json`: summary with final per-env returns and lengths.
- `trajectories.json`: per-env per-step data (optionally with raw frames).
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Any

import imageio.v2 as imageio
import math
import matplotlib
import mlflow
import numpy as np
import torch
import tyro
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import (
    SubprocVecEnv,
    VecEnv,
    VecFrameStack,
    VecNormalize,
    VecTransposeImage,
)

from src import run_path
from src.envs.visual_pendulum import VisualPendulum
from src.envs.visual_pendulum import angle_normalize as vp_angle_normalize
from src.wrapper.common_wrapper import ResizeObservation
from src.utils.mlflow import MlflowConfig, mlflow_monitoring

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback when tqdm missing
    tqdm = None


EnvId = Literal[
    "VisualPendulumClassicReward-v0",
    "VisualPendulumUpswingReward-v0",
]


@dataclass
class EvalConfig:
    checkpoint_path: Path
    seed: int
    n_steps: int
    n_envs: int

    env_id: EnvId = "VisualPendulumClassicReward-v0"
    device: str = "cuda:0"
    output_dir: Path = run_path / "artifacts" / "eval_vispendulum"

    include_raw_obs: bool = False
    include_state: bool = True

    n_frames_stack: int = 4

    apply_vecnormalize: bool = False
    vecnormalize_path: Optional[Path] = None

    save_video: bool = False
    video_fps: Optional[int] = None
    video_resolution: int = 512

    mlflow: MlflowConfig = field(
        default_factory=lambda: MlflowConfig(
            experiment_name=Path(__file__).stem,
        )
    )


def _maybe_set_matplotlib_backend() -> None:
    try:
        if not os.environ.get("DISPLAY"):
            matplotlib.use("Agg")
        else:
            matplotlib.use("TkAgg")
    except Exception:
        matplotlib.use("Agg")


def _make_env_factory(env_id: EnvId, monitor_dir: Path, seed: int):
    def _init():
        if env_id == "VisualPendulumClassicReward-v0":
            env = VisualPendulum(
                render_mode="rgb_array",
                screen_dim=500,
                costs_coefs=(1.0, 0.1, 0.001),
            )
        elif env_id == "VisualPendulumUpswingReward-v0":
            env = VisualPendulum(
                render_mode="rgb_array",
                screen_dim=500,
                costs_coefs=(2.0, 0.01, 0.00001),
            )
        else:
            raise ValueError(f"Unsupported env_id: {env_id}")

        env = TimeLimit(env, max_episode_steps=1024)
        env = ResizeObservation(env, (64, 64))
        env = Monitor(env, filename=str(monitor_dir / f"monitor_{seed}.csv"))
        # Set deterministic RNG per sub-env
        try:
            env.reset(seed=seed)
        except Exception:
            pass
        return env

    return _init


def _make_render_env(env_id: EnvId, screen_dim: int):
    if env_id == "VisualPendulumClassicReward-v0":
        env = VisualPendulum(
            render_mode="rgb_array",
            screen_dim=screen_dim,
            costs_coefs=(1.0, 0.1, 0.001),
        )
    elif env_id == "VisualPendulumUpswingReward-v0":
        env = VisualPendulum(
            render_mode="rgb_array",
            screen_dim=screen_dim,
            costs_coefs=(2.0, 0.01, 0.00001),
        )
    else:
        raise ValueError(f"Unsupported env_id: {env_id}")

    env = TimeLimit(env, max_episode_steps=1024)
    return env


def _auto_locate_vecnormalize(checkpoint_path: Path) -> Optional[Path]:
    candidates = [
        checkpoint_path.parent / "vecnormalize_stats.pkl",
        checkpoint_path.parent.parent / "vecnormalize_stats.pkl",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _to_jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.float32, np.float64)):
        return float(x)
    if isinstance(x, (np.integer, np.int32, np.int64)):
        return int(x)
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    return x


@mlflow_monitoring()
def evaluate(config: EvalConfig) -> None:
    logger = logging.getLogger(__name__)
    logger.info(
        "Starting evaluation: checkpoint=%s, seed=%d, n_envs=%d, n_steps=%d",
        config.checkpoint_path,
        config.seed,
        config.n_envs,
        config.n_steps,
    )
    # Seeds
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    set_random_seed(config.seed)
    _maybe_set_matplotlib_backend()

    # Output dirs
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    monitor_dir = output_dir / "monitor"
    monitor_dir.mkdir(parents=True, exist_ok=True)

    # Build vectorized env (always Subproc)
    env_fns = [
        _make_env_factory(config.env_id, monitor_dir, config.seed + i)
        for i in range(config.n_envs)
    ]
    venv: VecEnv = SubprocVecEnv(env_fns)
    venv = VecFrameStack(venv, n_stack=config.n_frames_stack)
    venv = VecTransposeImage(venv)

    # Optional VecNormalize
    if config.apply_vecnormalize:
        stats_path = config.vecnormalize_path or _auto_locate_vecnormalize(
            config.checkpoint_path
        )
        if stats_path is None:
            raise FileNotFoundError(
                "VecNormalize requested but stats file not found. Provide --vecnormalize-path or place vecnormalize_stats.pkl near the checkpoint."
            )
        venv = VecNormalize.load(str(stats_path), venv)
        venv.training = False
        # Keep rewards unnormalized when reading; agent actions unaffected as obs are not normalized in training
        venv.norm_reward = False

    video_dir: Optional[Path] = None
    video_buffers: Optional[list[list[np.ndarray]]] = None
    render_envs: Optional[list] = None
    frame_capture_interval = 1
    video_output_fps: float = float(VisualPendulum.metadata.get("render_fps", 30))
    effective_video_resolution: Optional[int] = None
    if config.save_video:
        video_dir = output_dir / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        video_buffers = [[] for _ in range(config.n_envs)]
        base_fps = max(1, int(VisualPendulum.metadata.get("render_fps", 30)))
        target_fps = (
            config.video_fps if config.video_fps and config.video_fps > 0 else base_fps
        )
        if target_fps < base_fps:
            frame_capture_interval = max(1, math.ceil(base_fps / target_fps))
            video_output_fps = base_fps / frame_capture_interval
        else:
            frame_capture_interval = 1
            video_output_fps = float(min(target_fps, base_fps))
        render_resolution = (
            config.video_resolution if config.video_resolution > 0 else 512
        )
        if render_resolution % 16 != 0:
            render_resolution = int(math.ceil(render_resolution / 16) * 16)
            print(
                f"[eval_ppo_vispendulum] Adjusted video resolution to {render_resolution} to align with macro block size."
            )
        effective_video_resolution = render_resolution
        render_envs = [
            _make_render_env(config.env_id, render_resolution)
            for _ in range(config.n_envs)
        ]

    # Load model
    model = PPO.load(str(config.checkpoint_path), device=config.device)

    # Reset
    venv.seed(config.seed)
    obs = venv.reset()

    if config.save_video and video_buffers is not None and render_envs is not None:
        for idx, render_env in enumerate(render_envs):
            init_obs, _ = render_env.reset(seed=config.seed + idx)
            if init_obs is not None:
                init_frame = np.ascontiguousarray(np.asarray(init_obs, dtype=np.uint8))
                video_buffers[idx].append(init_frame)

    # Per-env trackers
    finished = np.zeros(config.n_envs, dtype=bool)
    returns = np.zeros(config.n_envs, dtype=np.float64)
    lengths = np.zeros(config.n_envs, dtype=np.int32)

    # Trajectory buffers
    trajectories = [
        {
            "env_index": i,
            "seed": int(config.seed + i),
            "steps": [],
        }
        for i in range(config.n_envs)
    ]

    progress_bar = (
        tqdm(
            total=config.n_steps,
            desc="Collecting trajectories",
            unit="step",
        )
        if tqdm is not None
        else None
    )

    step = 0
    while True:
        # Stop if all finished or we reached global max steps (for not-yet-finished envs, we will mark finished on reaching per-env cap below)
        if finished.all() or step >= config.n_steps:
            # Ensure any remaining active envs get capped length
            unmet = (~finished).nonzero()[0]
            for idx in unmet:
                finished[idx] = True
            break

        # Snapshot environment states prior to stepping (aligned with obs/actions)
        # Policy action
        actions, _ = model.predict(obs, deterministic=True)

        # Environment step
        next_obs, rewards, dones, infos = venv.step(actions)

        # Record per-env
        for i in range(config.n_envs):
            if finished[i]:
                continue

            r = float(rewards[i])
            d = bool(dones[i])

            step_record = {
                "t": int(step),
                "action": float(
                    actions[i][0] if np.ndim(actions[i]) > 0 else actions[i]
                ),
                "reward": r,
                "done": d,
            }

            # Include state (normalized angle, angular velocity)
            if config.include_state:
                try:
                    info_state = (
                        infos[i].get("state")
                        if isinstance(infos, (list, tuple))
                        else None
                    )
                    if info_state is not None:
                        theta = float(info_state[0])
                        thetadot = float(info_state[1])
                        step_record["norm_angle"] = float(vp_angle_normalize(theta))
                        step_record["angular_vel"] = thetadot
                except Exception:
                    # Fallback: omit state fields
                    pass

            hi_frame: Optional[np.ndarray] = None
            hi_done_flag = False
            if (
                config.save_video
                and video_buffers is not None
                and render_envs is not None
            ):
                try:
                    hi_action = np.array(actions[i], dtype=np.float32, copy=False)
                    if hi_action.shape == ():
                        hi_action = hi_action.reshape(1)
                    hi_env = render_envs[i]
                    hi_obs, _, hi_term, hi_trunc, _ = hi_env.step(hi_action)
                    hi_done_flag = bool(hi_term or hi_trunc)
                    if hi_obs is not None:
                        hi_frame = np.ascontiguousarray(
                            np.asarray(hi_obs, dtype=np.uint8)
                        )
                except Exception:
                    hi_frame = None

            raw_frame: Optional[np.ndarray] = None
            if config.include_raw_obs:
                try:
                    current_obs = obs[i]
                    if current_obs.ndim == 3:
                        if (
                            current_obs.shape[0] >= 3
                            and current_obs.shape[1] >= 3
                            and current_obs.shape[2] >= 3
                        ):
                            last_frame = current_obs[-3:, :, :]
                            raw_frame = np.transpose(last_frame, (1, 2, 0))
                        elif current_obs.shape[-1] >= 3:
                            raw_frame = current_obs[..., -3:]
                    elif current_obs.ndim == 4 and current_obs.shape[0] == 1:
                        squeeze_obs = np.squeeze(current_obs, axis=0)
                        if squeeze_obs.ndim == 3 and squeeze_obs.shape[0] >= 3:
                            last_frame = squeeze_obs[-3:, :, :]
                            raw_frame = np.transpose(last_frame, (1, 2, 0))
                        elif squeeze_obs.ndim == 3 and squeeze_obs.shape[-1] >= 3:
                            raw_frame = squeeze_obs[..., -3:]
                    if raw_frame is not None:
                        raw_frame = np.ascontiguousarray(
                            raw_frame.astype(np.uint8, copy=False)
                        )
                except Exception:
                    raw_frame = None

            if config.save_video and video_buffers is not None and hi_frame is not None:
                should_capture = frame_capture_interval <= 1 or (
                    (step + 1) % frame_capture_interval == 0
                )
                if d or hi_done_flag or lengths[i] + 1 >= config.n_steps:
                    should_capture = True
                if should_capture:
                    video_buffers[i].append(hi_frame)

            if config.include_raw_obs and raw_frame is not None:
                step_record["raw_obs_shape"] = [
                    int(raw_frame.shape[0]),
                    int(raw_frame.shape[1]),
                    int(raw_frame.shape[2]),
                ]
                step_record["raw_obs_dtype"] = "uint8"
                step_record["raw_obs"] = _to_jsonable(raw_frame)

            trajectories[i]["steps"].append(step_record)

            returns[i] += r
            lengths[i] += 1

            # Mark finished on done or per-env step cap
            if d or lengths[i] >= config.n_steps:
                finished[i] = True

        obs = next_obs
        step += 1

        if progress_bar is not None:
            progress_bar.update(1)

    # Summaries
    if progress_bar is not None:
        progress_bar.close()

    for i in range(config.n_envs):
        trajectories[i]["episode_return"] = float(returns[i])
        trajectories[i]["episode_length"] = int(lengths[i])

    # Save JSON outputs and log metrics
    rewards_array = np.asarray(returns, dtype=np.float64)
    lengths_array = np.asarray(lengths, dtype=np.float64)

    summary_metrics = {
        "mean": float(np.mean(rewards_array)),
        "median": float(np.median(rewards_array)),
        "std": float(np.std(rewards_array, ddof=0)),
        "min": float(np.min(rewards_array)),
        "max": float(np.max(rewards_array)),
        "percentile_25": float(np.percentile(rewards_array, 25)),
        "percentile_75": float(np.percentile(rewards_array, 75)),
    }
    summary_metrics["iqr"] = (
        summary_metrics["percentile_75"] - summary_metrics["percentile_25"]
    )

    rewards_summary = {
        "checkpoint": str(config.checkpoint_path),
        "seed": int(config.seed),
        "n_envs": int(config.n_envs),
        "n_steps": int(config.n_steps),
        "env_id": config.env_id,
        "device": config.device,
        "final_rewards": _to_jsonable(rewards_array),
        "episode_lengths": _to_jsonable(lengths_array),
        "summary_metrics": summary_metrics,
    }

    rewards_path = output_dir / "rewards.json"
    with rewards_path.open("w") as f:
        json.dump(rewards_summary, f, indent=2)
    logger.info("Saved rewards summary to %s", rewards_path)

    trajectories_payload = {
        "meta": {
            "checkpoint": str(config.checkpoint_path),
            "seed": int(config.seed),
            "n_envs": int(config.n_envs),
            "n_steps": int(config.n_steps),
            "env_id": config.env_id,
            "include_raw_obs": bool(config.include_raw_obs),
            "include_state": bool(config.include_state),
            "n_frames_stack": int(config.n_frames_stack),
            "video_resolution": int(
                effective_video_resolution
                if effective_video_resolution is not None
                else config.video_resolution
            ),
        },
        "trajectories": trajectories,
    }

    trajectories_path = output_dir / "trajectories.json"
    with trajectories_path.open("w") as f:
        json.dump(trajectories_payload, f)
    logger.info("Saved trajectories payload to %s", trajectories_path)

    # Log metrics to MLflow
    for idx, value in enumerate(rewards_array):
        mlflow.log_metric("final_reward", float(value), step=int(idx))
        mlflow.log_metric("episode_length", float(lengths_array[idx]), step=int(idx))

    for key, value in summary_metrics.items():
        mlflow.log_metric(f"summary_{key}", float(value))

    mlflow.log_metric("summary_episode_length_mean", float(np.mean(lengths_array)))
    mlflow.log_metric(
        "summary_episode_length_std", float(np.std(lengths_array, ddof=0))
    )

    logger.info(
        "Rollout complete after %d env-steps. Reward mean=%.3f ± %.3f (iqr=%.3f)",
        int(step),
        summary_metrics["mean"],
        summary_metrics["std"],
        summary_metrics["iqr"],
    )
    logger.info(
        "Per-env returns: %s",
        ", ".join(
            f"env{idx}={reward:.2f} (len={int(lengths_array[idx])})"
            for idx, reward in enumerate(rewards_array)
        ),
    )

    # Attach outputs as MLflow artifacts
    mlflow.log_artifact(str(rewards_path))
    mlflow.log_artifact(str(trajectories_path))

    if render_envs is not None:
        for env in render_envs:
            env.close()

    venv.close()

    if config.save_video and video_dir is not None and video_buffers is not None:
        video_paths: list[Path] = []

        non_empty_buffers = sum(1 for frames in video_buffers if frames)
        if non_empty_buffers == 0:
            logger.warning("No frames captured for video export; skipping encoding.")
        else:
            logger.info(
                "Encoding %d video(s) at ~%.2f fps to %s",
                non_empty_buffers,
                video_output_fps,
                video_dir,
            )

        if non_empty_buffers > 0:

            def _encode_video(target_path: Path, frames: list[np.ndarray]) -> Path:
                with imageio.get_writer(
                    str(target_path), fps=video_output_fps
                ) as writer:
                    for frame in frames:
                        writer.append_data(frame)
                return target_path

            tasks: list[tuple[Path, Any]] = []
            max_workers = min(max(1, non_empty_buffers), os.cpu_count() or 1)

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                iterator = enumerate(video_buffers)
                if tqdm is not None:
                    iterator = tqdm(
                        list(enumerate(video_buffers)),
                        total=config.n_envs,
                        desc="Encoding videos",
                        unit="env",
                    )
                for idx, frames in iterator:
                    if not frames:
                        continue
                    video_path = (
                        video_dir / f"{config.env_id}_seed{config.seed}_env{idx}.mp4"
                    )
                    logger.debug(
                        "Submitting video encoding for env %d with %d frames -> %s",
                        idx,
                        len(frames),
                        video_path,
                    )
                    future = executor.submit(_encode_video, video_path, frames)
                    tasks.append((video_path, future))

            for video_path, future in tasks:
                future.result()
                video_paths.append(video_path)

            for video_path in video_paths:
                mlflow.log_artifact(str(video_path))
                logger.info("Logged video artifact: %s", video_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
    )
    cfg = tyro.cli(EvalConfig)
    evaluate(cfg)
