# Franka Xbox Teleoperation and Pick-Cube Diffusion Policy

Small Isaac Lab utilities for teleoperating a Franka Panda with an Xbox controller, collecting demonstrations, and training a low-dimensional diffusion policy.

## Overview

This repository currently supports two teleoperation environments:
- `simple_room`
- `pick_cube_task`

It also includes an offline imitation-learning pipeline built from teleoperated demonstrations.

Current scope of the diffusion pipeline:
- supported task: `pick_cube_task` only
- observation type: low-dimensional policy observations only
- collection mode: intended for `--num_envs 1`

## Screenshots

### `simple_room`

![Franka teleoperation in simple room](simple_room.png)

### `pick_cube_task`

![Franka teleoperation in pick cube task](pick_cube_task.png)

## Repository Structure

- `launch_teleoperation_demos.py`: launch live Xbox teleoperation in Isaac Sim / Isaac Lab.
- `task_environment.py`: shared teleoperation task code for `simple_room` and `pick_cube_task`.
- `collect_dataset.py`: collect teleoperated demonstrations for `pick_cube_task`.
- `pick_cube_dataset.py`: dataset storage, loading, normalization, and windowed training dataset utilities.
- `diffusion_policy.py`: low-dimensional diffusion policy model and diffusion scheduler.
- `train_diffusion_policy.py`: offline training entry point for the diffusion policy.
- `simple_room_dump.txt`: reference dump of prim paths from the Isaac Sim `Simple_Room` scene.

## Requirements

This repo assumes you already have a working Isaac Sim / Isaac Lab Python environment.

Minimum expected dependencies:
- NVIDIA Isaac Sim
- Isaac Lab
- `pygame`
- `torch`
- `numpy`
- an Xbox-compatible controller recognized by SDL / `pygame`

In this workspace, the intended interpreter is:

```bash
/home/dichen/anaconda3/envs/isaac_esl_project/bin/python
```

If your environment has user-site package conflicts, run with:

```bash
PYTHONNOUSERSITE=1 /home/dichen/anaconda3/envs/isaac_esl_project/bin/python <script>.py
```

## Quick Start

### 1. Live teleoperation in `simple_room`

```bash
/home/dichen/anaconda3/envs/isaac_esl_project/bin/python launch_teleoperation_demos.py \
  --environment simple_room
```

### 2. Live teleoperation in `pick_cube_task`

```bash
/home/dichen/anaconda3/envs/isaac_esl_project/bin/python launch_teleoperation_demos.py \
  --environment pick_cube_task \
  --num_envs 1
```

### 3. Collect demonstrations for `pick_cube_task`

```bash
PYTHONNOUSERSITE=1 /home/dichen/anaconda3/envs/isaac_esl_project/bin/python collect_dataset.py \
  --dataset_dir data/pick_cube_task_demos
```

### 4. Train a diffusion policy on the collected dataset

```bash
/home/dichen/anaconda3/envs/isaac_esl_project/bin/python train_diffusion_policy.py \
  --dataset_dir data/pick_cube_task_demos \
  --output_dir runs/diffusion_policy_pick_cube
```

## Xbox Controls

Shared controls used by the teleoperation scripts:
- Left stick: translate end effector in X / Y
- D-pad up / down: translate end effector in Z
- Right stick: roll / pitch
- D-pad left / right: yaw
- Right trigger: increase speed
- Left trigger: decrease speed
- `A`: close gripper
- `B`: open gripper
- `Y`: reset to home pose

Additional controls in dataset collection:
- `X`: discard current in-memory episode and reset
- `Y`: save current episode and reset

## Workflow Details

### Teleoperation

`launch_teleoperation_demos.py` is the live control entry point.

What it does:
1. Starts Isaac Sim through `AppLauncher`.
2. Creates the Xbox controller interface with `pygame`.
3. Builds the requested environment through `task_environment.py`.
4. Converts controller input into task-specific robot commands.
5. Steps the environment until the simulator is closed or a step limit is reached.

Supported environments:
- `simple_room`
- `pick_cube_task`

### Dataset Collection

`collect_dataset.py` records demonstrations for `pick_cube_task`.

What it stores per step:
- observation
- action
- reward
- `terminated`
- `truncated`
- success label

Dataset layout:
- `metadata.json`: dataset schema and dimensions
- `episodes.jsonl`: one summary record per saved episode
- `episodes/episode_xxxxxx.npz`: per-episode compressed arrays

Each episode file contains:
- `observations`: shape `(T, obs_dim)`
- `actions`: shape `(T, action_dim)`
- `rewards`: shape `(T,)`
- `terminated`: shape `(T,)`
- `truncated`: shape `(T,)`
- `success`: shape `(T,)`

### Diffusion Training

The diffusion pipeline is implemented by:
- `pick_cube_dataset.py`
- `diffusion_policy.py`
- `train_diffusion_policy.py`

Training flow:
1. Load the saved demonstration episodes.
2. Compute normalization statistics from the training split.
3. Build fixed-length observation and action windows.
4. Add Gaussian noise to future action chunks.
5. Train the model to predict that noise.
6. Save `latest.pt`, `best.pt`, and run metadata.

## Script Guide

### `launch_teleoperation_demos.py`

Live Xbox teleoperation launcher for both supported environments.

### `task_environment.py`

Shared controller, task wrappers, reset utilities, and task-specific command logic.

### `collect_dataset.py`

Teleoperation data collection script for `pick_cube_task` only.

### `pick_cube_dataset.py`

Dataset writer / loader, stats computation, and PyTorch window dataset utilities.

### `diffusion_policy.py`

Diffusion model components for low-dimensional action-chunk prediction.

### `train_diffusion_policy.py`

Offline trainer for demonstrations collected from `pick_cube_task`.

## Limitations

- The diffusion-policy workflow supports `pick_cube_task` only.
- The current imitation-learning setup uses low-dimensional observations, not RGB images.
- Dataset collection is intended for a single environment instance.
- `simple_room` depends on Isaac Sim runtime components and external Isaac Nucleus assets.
- This repository does not currently include packaged environment setup or automated tests.

## Notes

- `launch_teleoperation_demos.py` is the main script for manual teleoperation.
- If `collect_dataset.py` behaves differently from the teleop launcher, check your Python environment first, especially mixed `numpy` or user-site package conflicts.
- Workspace assets are loaded from Isaac Nucleus and are not stored in this repository.
