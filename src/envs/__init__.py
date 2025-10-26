"""Environment registrations for the Multi-CALF package."""

from gymnasium.envs.registration import WrapperSpec, register
from gymnasium.error import Error as GymError

from src.envs.underwaterdrone import UnderwaterDroneEnv
from src.envs.visual_pendulum import VisualPendulum

__all__ = ["UnderwaterDroneEnv", "VisualPendulum"]


def _register_underwater_drone():
    try:
        register(
            id="UnderwaterDrone-v0",
            entry_point="src.envs.underwaterdrone:UnderwaterDroneEnv",
            max_episode_steps=1000,
        )
    except GymError:
        # Gymnasium raises if the id is already registered; ignore in that case.
        pass


_register_underwater_drone()


# def _register_visual_pendulum():
#     try:
#         register(
#             id="VisualPendulum-v0",
#             entry_point="src.envs.visual_pendulum:VisualPendulum",
#             max_episode_steps=200,
#         )
#     except GymError:
#         # Gymnasium raises if the id is already registered; ignore in that case.
#         pass


# _register_visual_pendulum()


def _register_visual_pendulum_variant(
    env_id: str, costs_coefs: tuple[float, float, float]
):
    try:
        register(
            id=env_id,
            entry_point="src.envs.visual_pendulum:VisualPendulum",
            max_episode_steps=200,
            kwargs={
                "render_mode": "rgb_array",
                "costs_coefs": costs_coefs,
            },
            additional_wrappers=[
                WrapperSpec(
                    name="ResizeObservation",
                    entry_point="src.wrapper.common_wrapper:ResizeObservation",
                    kwargs={"shape": (64, 64)},
                ),
            ],
        )
    except GymError:
        # Already registered; ignore
        pass


_register_visual_pendulum_variant(
    env_id="VisualPendulumClassicReward-v0",
    costs_coefs=(1.0, 0.1, 0.001),
)
_register_visual_pendulum_variant(
    env_id="VisualPendulumUpswingReward-v0",
    costs_coefs=(2.0, 0.01, 0.00001),
)
