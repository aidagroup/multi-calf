import os
import random
from typing import Tuple

import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecFrameStack,
    VecTransposeImage,
)
from vp_src.mygym.my_pendulum import (
    PendulumVisualNoArrowParallelizable as VpVisualNoArrow,
)

from src.envs.visual_pendulum import VisualPendulum as LocalVisualPendulum
from src.wrapper.common_wrapper import ResizeObservation


def compare_images(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
    mae = float(diff.mean())
    maxe = float(diff.max())
    return mae, maxe


def _seed_all(seed: int):
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass
    random.seed(seed)
    np.random.seed(seed)


def _build_single(env_ctor, episode_timesteps: int, size: Tuple[int, int]):
    env = env_ctor()
    env = TimeLimit(env, max_episode_steps=episode_timesteps)
    env = ResizeObservation(env, size)
    return env


def _make_env(env_ctor, episode_timesteps: int, size: Tuple[int, int], seed: int):
    def _init():
        _seed_all(seed)
        env = env_ctor()
        env = TimeLimit(env, max_episode_steps=episode_timesteps)
        env = ResizeObservation(env, size)
        env.reset(seed=seed)
        return env

    return _init


def _vec_compare(vec_a, vec_b, steps: int, rng: np.random.Generator):
    for t in range(steps):
        # Generate deterministic batched actions: (num_envs, action_dim)
        num_envs = vec_a.num_envs
        act_shape = vec_a.action_space.shape
        actions = rng.uniform(
            low=-2.0,
            high=2.0,
            size=(num_envs,) + act_shape,
        ).astype(np.float32)
        obs_a, rew_a, _, _ = vec_a.step(actions)
        obs_b, rew_b, _, _ = vec_b.step(actions)
        if (t + 1) % 1000 == 0:
            mae = float(np.abs(obs_a.astype(np.int32) - obs_b.astype(np.int32)).mean())
            maxe = float(np.abs(obs_a.astype(np.int32) - obs_b.astype(np.int32)).max())
            rdiff = float(np.asarray(rew_a).mean() - np.asarray(rew_b).mean())
            print(
                f"vec step {t + 1:05d}: mae={mae:.3f} maxe={maxe} rewardΔ={rdiff:+.4f}"
            )


def main():
    seed = 42
    steps = 10000
    episode_timesteps = 1024
    size = (64, 64)
    rng = np.random.default_rng(seed)

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

    # Single-env parity (no vectorization)
    def raw_vp():
        return VpVisualNoArrow(render_mode="rgb_array")
    def raw_local():
        return LocalVisualPendulum(render_mode="rgb_array", screen_dim=500)

    vp_env = _build_single(raw_vp, episode_timesteps, size)
    local_env = _build_single(raw_local, episode_timesteps, size)

    obs_local, _ = local_env.reset(seed=seed)
    obs_vp, _ = vp_env.reset(seed=seed)
    mae, maxe = compare_images(obs_local, obs_vp)
    print(f"single reset: mae={mae:.3f}, maxe={maxe}")
    for t in range(steps):
        action = rng.uniform(low=-2.0, high=2.0, size=(1,))
        ob_l, rw_l, _, _, _ = local_env.step(action)
        ob_v, rw_v, _, _, _ = vp_env.step(action)
        if (t + 1) % 1000 == 0:
            mae, maxe = compare_images(ob_l, ob_v)
            print(
                f"single step {t + 1:05d}: mae={mae:.3f} maxe={maxe} rewardΔ={float(rw_l - rw_v):+.4f}"
            )

    local_env.close()
    vp_env.close()

    # DummyVecEnv parity with training wrappers (FrameStack + Transpose)
    _seed_all(seed)
    n_envs = 4
    make_local = [
        _make_env(raw_local, episode_timesteps, size, seed + i) for i in range(n_envs)
    ]
    make_vp = [
        _make_env(raw_vp, episode_timesteps, size, seed + i) for i in range(n_envs)
    ]

    vec_l = DummyVecEnv(make_local)
    vec_l = VecFrameStack(vec_l, n_stack=4)
    vec_l = VecTransposeImage(vec_l)

    vec_v = DummyVecEnv(make_vp)
    vec_v = VecFrameStack(vec_v, n_stack=4)
    vec_v = VecTransposeImage(vec_v)

    vec_l.reset()
    vec_v.reset()
    _vec_compare(vec_l, vec_v, steps, rng)

    vec_l.close()
    vec_v.close()

    # SubprocVecEnv parity (spawn)
    _seed_all(seed)
    vec_l = SubprocVecEnv(make_local, start_method="spawn")
    vec_l = VecFrameStack(vec_l, n_stack=4)
    vec_l = VecTransposeImage(vec_l)

    vec_v = SubprocVecEnv(make_vp, start_method="spawn")
    vec_v = VecFrameStack(vec_v, n_stack=4)
    vec_v = VecTransposeImage(vec_v)

    vec_l.reset()
    vec_v.reset()
    _vec_compare(vec_l, vec_v, steps, rng)

    vec_l.close()
    vec_v.close()


if __name__ == "__main__":
    main()
