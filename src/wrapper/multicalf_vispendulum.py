from abc import ABC, abstractmethod
from typing import Optional, Union

import numpy as np
import torch
from gymnasium import Wrapper
from stable_baselines3 import PPO, TD3
from stable_baselines3.common.vec_env import VecEnv


class WrappedAgent(ABC):
    def __init__(self, model: Union[PPO, TD3]):
        self.model = model

    @abstractmethod
    def get_value(self, obs: np.ndarray) -> float:
        pass

    @abstractmethod
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        pass


class PPOWrappedAgent(WrappedAgent):
    def __init__(self, model: PPO, deterministic: bool = True):
        super().__init__(model)
        self.deterministic = deterministic

    def get_value(self, obs: np.ndarray) -> float:
        with torch.no_grad():
            if obs.ndim == 1:
                tensor_obs = torch.tensor(obs.reshape(1, -1), device=self.model.device)
            else:
                tensor_obs = torch.tensor(obs, device=self.model.device)

            values = self.model.policy.predict_values(tensor_obs).cpu().numpy()

            if obs.ndim == 1:
                return values[0][0]
            else:
                return values

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        return self.model.predict(obs, deterministic=self.deterministic)[0]


class TD3WrappedAgent(WrappedAgent):
    def __init__(self, model: TD3, deterministic: bool = True):
        super().__init__(model)
        self.deterministic = deterministic

    def get_action(self, obs: np.ndarray) -> float:
        return self.model.policy.predict(obs, deterministic=self.deterministic)[0]

    def get_value(self, obs: np.ndarray) -> float:
        with torch.no_grad():
            action = self.model.policy.predict(obs, deterministic=True)[0]
            critics = self.model.critic(
                torch.tensor(obs, device=self.model.device),
                torch.tensor(action, device=self.model.device),
            )
            return np.maximum(critics[0].cpu().numpy(), critics[1].cpu().numpy())


def wrap_model(model: Union[PPO, TD3], deterministic: bool = True) -> WrappedAgent:
    if isinstance(model, PPO):
        return PPOWrappedAgent(model, deterministic)
    elif isinstance(model, TD3):
        return TD3WrappedAgent(model, deterministic)
    else:
        raise ValueError(f"Unsupported model type: {type(model)}")


class MultiCALFWrapper(Wrapper):
    def __init__(
        self,
        env: VecEnv,
        model_base: Union[PPO, TD3],
        model_alt: Union[PPO, TD3],
        calf_change_rate=0.01,
        relaxprob_init=0.5,
        relaxprob_factor=1.0,
        seed: Optional[int] = None,
    ):
        super().__init__(env)
        self.model_base = wrap_model(model_base)
        self.model_alt = wrap_model(model_alt)
        self.calf_change_rate = calf_change_rate
        self.relaxprob_init = relaxprob_init
        self.relaxprob_factor = relaxprob_factor
        self.relaxprob = float(self.relaxprob_init)
        self.np_rng = np.random.default_rng(seed=seed)

    def step(self, base_action: np.ndarray):
        base_value = self.model_base.get_value(self.obs)
        base_value_increase = base_value - self.best_base_value

        alt_value = self.model_alt.get_value(self.obs)
        alt_value_increase = alt_value - self.best_alt_value

        is_base_value_increase = base_value_increase >= self.calf_change_rate
        is_alt_value_increase = alt_value_increase >= self.calf_change_rate

        self.best_base_value = np.where(
            is_base_value_increase, base_value, self.best_base_value
        )
        self.best_alt_value = np.where(
            is_alt_value_increase, alt_value, self.best_alt_value
        )

        alt_action = self.model_alt.get_action(self.obs)
        is_relaxprob_fired = (
            self.np_rng.random(size=base_value_increase.shape) < self.relaxprob
        )

        action = np.where(
            is_base_value_increase,
            np.where(is_relaxprob_fired, alt_action, base_action),
            np.where(is_relaxprob_fired, base_action, alt_action),
        )

        if action.ndim == base_action.ndim == 1:
            is_base_action_applied = bool(np.all(np.isclose(action, base_action)))
        elif action.ndim == base_action.ndim:
            is_base_action_applied = np.all(
                np.isclose(action, base_action), axis=-1, keepdims=True
            )
        else:
            is_base_action_applied = bool(np.all(np.isclose(action, base_action)))

        env_step_output = list(self.env.step(action))
        next_obs, info = env_step_output[0], env_step_output[-1]
        self.obs = np.copy(next_obs)

        if isinstance(info, tuple):
            info = list(info)

        if isinstance(info, list):  # vectorized env
            for i in range(len(info)):
                info[i] |= {
                    "calf.relaxprob": np.copy(self.relaxprob),
                    "calf.increase_happened": (base_value_increase >= 0)[i, 0],
                    "calf.base_action_applied": is_base_action_applied[i, 0],
                    "calf.action": action[i, :],
                }
        else:  # single env
            info |= {
                "calf.relaxprob": np.copy(self.relaxprob),
                "calf.increase_happened": bool(np.all(base_value_increase >= 0)),
                "calf.base_action_applied": bool(np.all(is_base_action_applied)),
                "calf.action": action,
            }
        env_step_output[-1] = info

        self.relaxprob *= self.relaxprob_factor
        return tuple(env_step_output)

    def reset(self, *args, **kwargs):
        self.relaxprob = float(self.relaxprob_init)
        reset_output = self.env.reset(*args, **kwargs)
        if isinstance(reset_output, tuple):
            self.obs = reset_output[0]
        else:
            self.obs = reset_output

        self.best_base_value = self.model_base.get_value(self.obs)
        self.best_alt_value = self.model_alt.get_value(self.obs)
        return np.copy(self.obs)
