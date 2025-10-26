from copy import copy

import numpy as np
import torch
from gymnasium import Wrapper


class CALFWrapper(Wrapper):
    """
    Description: Critic as a Lyapunov Function, realized as wrapper for a Gymnasium environment.
    """

    def __init__(
        self,
        env,
        base_model,
        alt_model,
        calf_change_rate: float = 0.01,
        init_relaxprob: float = 0.0,
        relaxprob_factor: float = 1.0,
        **kwargs,
    ):
        super().__init__(env)

        self.base_model = copy(base_model)
        self.alt_model = copy(alt_model)

        self.last_updated_base_value = 0
        self.last_updated_alt_value = 0

        self.current_base_value = 0
        self.current_alt_value = 0

        self.calf_change_rate = calf_change_rate

        self.init_relaxprob = init_relaxprob
        self.relaxprob_factor = relaxprob_factor
        self.relaxprob = init_relaxprob

        if "logger" not in kwargs or kwargs["logger"] is None:
            raise ValueError("Logger must be provided for CALFWrapper.")
        self.logger = kwargs["logger"]

        self.debug = kwargs.get("debug", False)

        self.last_action_mark = "base"

        # self.probability_to_take_base = 1.0
        self.relaxprob = init_relaxprob
        self.probability_increment = 0.005
        # self.probability_increment = 0.1

        # Value change in CALF is checked every `value_change_every_n_steps`
        self.value_change_every_n_steps = 1

        self.step_count = 0

        if self.debug:
            self.base_action_count = 0
            self.base_action_percentage = 0

            self.base_value_increase_count = 0
            self.base_value_increase_percentage = 0

            self.base_value_increase_count_base_action = 0

    def get_base_value(self, obs):
        with torch.no_grad():
            value_tensor = self.base_model.policy.predict_values(
                self.base_model.policy.obs_to_tensor(obs)[0]
            )
            return value_tensor.item()  # Convert single-element tensor to a scalar

    def get_alt_value(self, obs):
        with torch.no_grad():
            value_tensor = self.alt_model.policy.predict_values(
                self.alt_model.policy.obs_to_tensor(obs)[0]
            )
            return value_tensor.item()  # Convert single-element tensor to a scalar

    def update_relaxprob(self):
        self.relaxprob = self.relaxprob * self.relaxprob_factor

    def increase_relaxprob(self):
        self.relaxprob = np.min([1.0, self.relaxprob + self.probability_increment])

    def decrease_relaxprob(self):
        self.relaxprob = np.max([0.0, self.relaxprob - self.probability_increment])

    def step(self, agent_action):
        # Update value estimates every `self.value_change_every_n_steps` steps
        if self.step_count % self.value_change_every_n_steps == 0:
            self.current_base_value = self.get_base_value(self.current_obs)
            self.current_alt_value = self.get_alt_value(self.current_obs)

        # Update step counter after value update check
        self.step_count += 1

        base_value_change = self.current_base_value - self.last_updated_base_value
        alt_value_change = self.current_alt_value - self.last_updated_alt_value

        is_base_value_increase = base_value_change >= self.calf_change_rate
        is_alt_value_increase = alt_value_change >= self.calf_change_rate

        if 1:
            # if is_base_value_increase:
            self.last_updated_base_value = self.current_base_value

        if is_alt_value_increase:
            self.last_updated_alt_value = self.current_alt_value

        # Action selection using CALF pattern
        if is_base_value_increase:
            if self.last_action_mark == "base":
                action = agent_action
                self.increase_relaxprob()

                if self.debug:
                    # self.base_action_count += 1
                    self.base_value_increase_count_base_action += 1

            else:
                action, _ = self.alt_model.predict(self.current_obs, deterministic=True)
                # action, _ = self.alt_model.predict(self.current_obs)
                # self.decrease_relaxprob()

            if self.debug:
                self.base_value_increase_count += 1

        # else:

        #     if self.last_action_mark == "base":
        #         # self.decrease_relaxprob()
        #         pass
        #     else:
        #         # self.increase_relaxprob()
        #         pass

        #     if np.random.random() <= self.relaxprob:
        #         action = agent_action
        #         self.last_action_mark = "base"

        #         if self.debug:
        #             self.base_action_count += 1

        #     else:
        #         # action, _ = self.alt_model.predict(self.current_obs, deterministic=True)
        #         action, _ = self.alt_model.predict(self.current_obs)
        #         self.last_action_mark = "alt"

        # Action selection by direct probability
        if np.random.random() <= self.relaxprob:
            action = agent_action
            self.last_action_mark = "base"

            if self.debug:
                self.base_action_count += 1

        else:
            action, _ = self.alt_model.predict(self.current_obs, deterministic=True)
            self.last_action_mark = "alt"

        if self.debug and self.step_count % 25 == 0:
            # self.base_value_increase_percentage = self.base_value_increase_count * self.value_change_every_n_steps / self.step_count * 100
            self.base_action_percentage = self.base_action_count / self.step_count * 100

            self.base_value_increase_percentage_base_action = (
                self.base_value_increase_count_base_action
                * self.value_change_every_n_steps
                / self.step_count
                * 100
            )

            print(
                f"---DEBUG--- Base value on base action increase percentage: {self.base_value_increase_percentage_base_action:.2f} %"
            )
            # print(f"---DEBUG--- Base action percentage: {self.base_action_percentage:.2f} %")
            # print(f"---DEBUG--- Base value increase percentage: {self.base_value_increase_percentage:.2f} %")
            print(
                f"---DEBUG--- Current relax probability: {self.relaxprob * 100:.2f} %"
            )
            # print(f"---DEBUG--- Current base model value estimate: {self.current_base_value:.2f}")

        # DEBUG
        # self.base_value_increase_percentage = self.base_value_increase_count / self.step_count * 100
        # if self.step_count % 50 == 0:
        #     print(f"---DEBUG--- Percentage of steps where base value increased: {self.base_value_increase_percentage:.2f} %")

        # DEBUG
        # self.base_action_percentage = self.base_action_count / self.step_count * 100
        # if self.step_count % 50 == 0:
        #     print(f"---DEBUG--- Base action percentage: {self.base_action_percentage:.2f} %")

        # if is_base_value_increase or np.random.random() <= self.relaxprob:
        #     action = agent_action
        #     self.debug and print("[DEBUG]: Line 12")
        # else:
        #     action, _ = self.alt_model.predict(self.current_obs, deterministic=True)
        #     self.debug and print("[DEBUG]: Line 14")

        # Update relax probability
        # self.debug and print("[DEBUG]: Line 16")

        # self.update_relaxprob()

        action, _ = self.alt_model.predict(self.current_obs)

        self.current_obs, reward, terminated, truncated, info = self.env.step(action)

        # self.debug and print("[DEBUG]: Line 5")

        return self.current_obs.copy(), reward, terminated, truncated, info

    # def step(self, agent_action):

    #     current_base_value = self.get_base_value(self.current_obs)
    #     current_alt_value = self.get_alt_value(self.current_obs)

    #     base_value_change = current_base_value - self.last_updated_base_value
    #     alt_value_change = current_alt_value - self.last_updated_alt_value

    #     is_base_value_increase = base_value_change >= self.calf_change_rate
    #     is_alt_value_increase = alt_value_change >= self.calf_change_rate

    #     if is_base_value_increase:
    #         self.last_updated_base_value = current_base_value
    #         if self.last_action_mark == "base":
    #             self.probability_to_take_base = np.min([ 1.0, self.probability_to_take_base + self.probability_increment ])
    #         else:
    #             self.probability_to_take_base = np.max([ 0.0, self.probability_to_take_base - self.probability_increment ])
    #     else:
    #         if self.last_action_mark == "alt":
    #             self.probability_to_take_base = np.min([ 1.0, self.probability_to_take_base + self.probability_increment ])
    #         else:
    #             self.probability_to_take_base = np.max([ 0.0, self.probability_to_take_base - self.probability_increment ])

    #     if is_alt_value_increase:
    #         self.last_updated_alt_value = current_alt_value

    #     # if base_value_change > alt_value_change:
    #     #     action = agent_action
    #     # else:
    #     #     action, _ = self.alt_model.predict(self.current_obs, deterministic=True)

    #     if np.random.random() <= self.probability_to_take_base:
    #         action = agent_action
    #         self.last_action_mark = "base"
    #     else:
    #         action, _ = self.alt_model.predict(self.current_obs, deterministic=True)
    #         self.last_action_mark = "alt"

    #     # Update relax probability
    #     self.debug and print("[DEBUG]: Line 16")
    #     self.update_relaxprob()

    #     self.current_obs, reward, terminated, truncated, info = self.env.step(action)

    #     self.debug and print("[DEBUG]: Line 5")

    #     return self.current_obs.copy(), reward, terminated, truncated, info

    def reset(self, **kwargs):
        # print("DEBUG: CALFWrapperCustomizedRelaxProb reset called inside parent class")

        self.current_obs, info = self.env.reset(**kwargs)

        # Reset CALF values
        self.last_updated_base_value = self.get_base_value(self.current_obs)
        self.last_updated_alt_value = self.get_alt_value(self.current_obs)

        # print(f"DEBUG: Observation after CALF parent class reset: {self.current_obs}")

        return self.current_obs.copy(), info
