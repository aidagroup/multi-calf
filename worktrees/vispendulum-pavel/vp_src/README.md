# [`src/`](./): directory for the source code for the project

This directory contains the core implementation of the project. Below is a detailed overview of each subdirectory and its purpose.

## Directory Structure

- [`agent/`](./agent) - Agents
  - User agent implementations
  - This folder contains classes compatinle with Stable-Baselines3 that at least contain `collect_rollouts` method
- [`callback/`](./callback) - Training Infrastructure
  - Contains callback implementations for Stable-Baselines3 agents
  - Handles training events, logging, and model checkpointing
- [`controller/`](./controller) - Control Algorithms
  - Contains classes of controllers not meant for training, but rather for ready usage
  - The module may also contain controllers based on neural network models, but without any training infrastructure like `collect_rollouts`. That is the difference to the `agents` module
- [`model/`](./model) - Neural Network Architectures
  - Contains custom neural network architectures for various usage, including within agents
- [`mygym/`](./mygym) - Custom Environment Implementations
  - Custom environment implementations compatible with Gymnasium
- [`utilities/`](./utilities) - Utility Functions and Classes
  - File I/O operations
  - Data visualization
  - MLflow experiment tracking
  - Performance metrics
- [`wrapper/`](./wrapper) - Environment Wrappers
  - Environment modification layers
  - Features the **CALFWrapper** (Critic As Lyapunov Function)
  - Implements state/reward transformations and additional monitoring

## Code Modifications
- Add new core functionality to the [`src/`](./) directory
- When modifying existing code, ensure backwards compatibility
- Verify that existing experiments and results remain valid
- Document all significant changes
