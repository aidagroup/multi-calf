import argparse
import os
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd
import torch


# Suppress pygame's messages in console
def suppress_pygame_output():
    devnull = open(os.devnull, "w")
    sys.stdout = devnull
    sys.stderr = devnull
    try:
        import pygame

        pygame.init()
    finally:
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__


suppress_pygame_output()

from stable_baselines3 import PPO
from vp_src.mygym.my_pendulum import PendulumVisual

# from vp_src.utilities.intercept_termination import signal_handler
from vp_src.utilities.mlflow_logger import create_logger, mlflow_monitoring
from vp_src.wrapper.calf_wrapper import CALFWrapper
from vp_src.wrapper.common_wrapper import (
    AddTruncatedFlagWrapper,
    ChannelStackWrapper,
    ResizeObservation,
)

# Suppress the specific warning. FIX IN FUTURE, DON'T LEAVE LIKE THIS!
warnings.filterwarnings("ignore", message="Tried to write empty key-value dict")

# Set the float format globally
pd.options.display.float_format = "{:.2f}".format

os.makedirs("logs", exist_ok=True)

# Global parameters
n_timesteps = 512
image_height = 64
image_width = 64

# Suppress pygame's messages in console
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"


# @rerun_if_error
@mlflow_monitoring(subfix="_0.1")
def main(args, **kwargs):
    # Register signal handlers
    # signal.signal(signal.SIGINT, lambda sig, frame: signal_handler(sig, frame))
    # signal.signal(signal.SIGTERM, lambda sig, frame: signal_handler(sig, frame))

    # if kwargs.get("use_mlflow"):
    logger = create_logger()

    # Set random seeds for reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(
        "----------------------------------This is an evalution script. Loading models..."
    )

    # Extract the file name without extension and folders
    script_filename = os.path.splitext(os.path.basename(__file__))[0]

    if args.feature_name:
        log_filename = f"{script_filename}_{args.feature_name}_seed_{args.seed}.csv"
        scenario_name = f"{script_filename}_{args.feature_name}_seed_{args.seed}"
    else:
        log_filename = f"{script_filename}_seed_{args.seed}.csv"
        scenario_name = f"{script_filename}_seed_{args.seed}"

    print("Scenario:", scenario_name)

    # Load models
    try:
        base_model = PPO.load(args.base_model)
    except Exception as e:
        raise RuntimeError("Base model was not loaded, specify please.") from e

    if args.calf:
        try:
            alt_model = PPO.load(args.alt_model)
        except Exception as e:
            raise RuntimeError(
                "Alternative model was not loaded, yet --calf option was specified."
            ) from e

    base_model.set_logger(logger)

    # Visual evaluation after training or loading
    # print("Starting evaluation...")

    # Environment for the agent (using 'rgb_array' mode)
    env_agent = PendulumVisual(render_mode="rgb_array")
    env_agent = AddTruncatedFlagWrapper(env_agent)
    env_agent = ResizeObservation(env_agent, (image_height, image_width))
    env_agent = ChannelStackWrapper(
        env_agent, n_stack=4
    )  # Non-vectorized equivalent of VecFrameStack

    # Apply CALF wrapper if --calf option was specified
    if args.calf:
        env_agent = CALFWrapper(
            env_agent,
            base_model=base_model,
            alt_model=alt_model,
            calf_change_rate=args.calf_change_rate,
            init_relaxprob=args.calf_init_relaxprob,
            relaxprob_factor=args.calf_relaxprob_factor,
            debug=args.debug,
            logger=logger,
        )

    # Set the seed directly for the environment
    obs, _ = env_agent.reset(seed=args.seed)

    info_dict = {
        "state": [],
        "action": [],
        "reward": [],
        "accumulated_reward": [],
    }
    accumulated_reward = np.float32(0)

    # Check if the --console flag is used
    if args.console:
        matplotlib.use("Agg")  # Use a non-GUI backend to disable graphical output
    else:
        matplotlib.use("TkAgg")

    # Environment for visualization (using 'human' mode)
    env_display = PendulumVisual(render_mode="rgb_array" if args.console else "human")
    env_display.reset(seed=args.seed)

    # Run the simulation with the trained agent again run until truncated
    for step_i in range(n_timesteps):
        action, _ = base_model.predict(
            obs, deterministic=True
        )  # Usage of deterministic=True in evaluation is recommended

        # Handle four or five return values
        result = env_agent.step(action)  # Take a step in the environment
        if len(result) == 4:
            obs, reward, done, info = result
            truncated = False
        else:
            obs, reward, done, truncated, info = result

        # Handle the display environment
        env_display.step(action)  # Step in the display environment to show animation

        if done:
            obs = env_agent.reset()  # Reset the agent's environment
            env_display.reset()  # Reset the display environment

        accumulated_reward += reward

        info_dict["state"].append(obs[0])
        info_dict["action"].append(action[0])
        info_dict["reward"].append(float(reward))
        info_dict["accumulated_reward"].append(float(accumulated_reward.copy()))

        base_model.logger.dump(step_i)

    # Close the environments
    env_agent.close()
    env_display.close()

    df = pd.DataFrame(info_dict)

    if args.log:
        df.to_csv("logs/" + log_filename)

    print("Log file:", log_filename)
    print("2-step tail data:")
    print(df.drop(columns=["state"]).tail(2))

    print("----------------------------------Evaluation done.")


if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--console",
        action="store_true",
        help="Disable graphical output for console-only mode.",
    )
    parser.add_argument(
        "--alt-model", type=str, help="Checkpoint to load CALF alternatvie model."
    )
    parser.add_argument(
        "--base-model", type=str, help="Checkpoint to load CALF base model."
    )
    parser.add_argument(
        "--log",
        action="store_true",
        help="Enable logging and printing of simulation data.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed for fixing pseudo-random number sequences.",
        default=42,
    )
    parser.add_argument("--feature-name", type=str, help="Feature name for logging.")
    parser.add_argument("--calf", action="store_true", help="Enable CALF wrapper.")
    parser.add_argument("--debug", action="store_true", help="Enable debug prints.")
    parser.add_argument(
        "--calf-init-relaxprob",
        type=float,
        help="Initial CALF relax probability.",
        default=0.0,
    )
    parser.add_argument(
        "--calf-change-rate",
        type=float,
        help="CALF reverse critic desired decay rate (in case of reward maximization).",
        default=0.01,
    )
    parser.add_argument(
        "--calf-relaxprob-factor",
        type=float,
        default=1.0,
        help="Relax probability fading factor for CALF.",
    )
    args = parser.parse_args()

    main(args)
