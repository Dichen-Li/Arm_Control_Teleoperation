# Arm Control Teleoperation

This repository contains small Isaac Lab utilities for teleoperating a Franka Panda with an Xbox controller and, for the `pick_cube_task`, collecting demonstrations and training a low-dimensional diffusion policy.

## Project Flow

There are now two main workflows in this repository.

### 1. Live Teleoperation

Use `launch_teleoperation_demos.py` when you want to manually control the robot in Isaac Sim.

Process:
1. Launch Isaac Sim through `AppLauncher`.
2. Create an Xbox controller interface through `pygame`.
3. Build the requested task through the shared code in `task_environment.py`.
4. Convert controller input into robot commands every control step.
5. Step the simulator or Isaac Lab task until the app closes or the configured step limit is reached.

### 2. Diffusion Policy Pipeline for `pick_cube_task`

Use this workflow when you want to train from teleoperated demonstrations.

Process:
1. Run `collect_dataset.py` to teleoperate the Isaac Lab pick-cube task.
2. Save successful or unsuccessful episodes to a dataset folder as compressed episode files.
3. Run `train_diffusion_policy.py` on that dataset.
4. The trainer builds windowed state-action samples, normalizes the data, and trains a diffusion model that predicts future action chunks from recent observations.

## Scripts

### `launch_teleoperation_demos.py`

Purpose:
- Entry point for live teleoperation.

What it does:
- Parses runtime arguments.
- Starts Isaac Sim.
- Creates the Xbox controller.
- Instantiates either `simple_room` or `pick_cube_task` through `task_environment.py`.
- Runs the teleoperation loop.

Typical use:
```bash
/home/dichen/anaconda3/envs/isaac_esl_project/bin/python launch_teleoperation_demos.py --environment simple_room
```

For pick cube:
```bash
/home/dichen/anaconda3/envs/isaac_esl_project/bin/python launch_teleoperation_demos.py --environment pick_cube_task --num_envs 1
```

### `task_environment.py`

Purpose:
- Shared teleoperation library used by the runtime scripts.

What it contains:
- `PygameXboxController`: reads the Xbox controller and exposes Cartesian teleop commands.
- `SimpleRoomTask`: standalone Franka control inside a simple Isaac Sim scene.
- `PickCubeTask`: Isaac Lab pick-cube teleoperation wrapper.
- Shared reset, scene-sync, and observation extraction utilities.

Process inside this file:
1. Read joystick state.
2. Convert stick, trigger, and button inputs into a 6D Cartesian twist plus gripper command.
3. Map that command to either:
- a standalone Differential IK controller for the simple room, or
- the Isaac Lab absolute IK action space for pick cube.
4. Step the target environment.

### `collect_dataset.py`

Purpose:
- Record teleoperated demonstrations for `pick_cube_task`.

What it does:
- Launches Isaac Sim.
- Creates a single-env `PickCubeTask`.
- Runs teleoperation.
- Stores per-step low-dimensional observations, actions, rewards, termination flags, and success labels.
- Writes each saved episode to `dataset_dir/episodes/episode_xxxxxx.npz`.

Collection process:
1. Reset the environment and start an empty in-memory episode buffer.
2. For each teleop step, read the current observation before action.
3. Apply the teleop action.
4. Record observation, action, reward, `terminated`, `truncated`, and success.
5. Save or discard the episode based on controller input or environment termination.

Collector controls:
- `A`: close gripper
- `B`: open gripper
- `X`: discard current in-memory episode and reset
- `Y`: save current episode and reset

Typical use:
```bash
/home/dichen/anaconda3/envs/isaac_esl_project/bin/python collect_dataset.py \
  --dataset_dir data/pick_cube_task_demos
```

### `pick_cube_dataset.py`

Purpose:
- Shared dataset utilities for demonstration storage and training.

What it does:
- Defines the in-memory `EpisodeBuffer` used during collection.
- Writes dataset metadata and per-episode files through `PickCubeDatasetWriter`.
- Loads saved datasets back into memory.
- Computes normalization statistics.
- Builds a windowed PyTorch dataset for offline training.

Training-data process in this file:
1. Load saved episodes.
2. Concatenate episode statistics to compute observation and action normalization.
3. Slice each episode into training windows.
4. Pad windows at the episode boundaries by clamping to the first or last valid step.

### `diffusion_policy.py`

Purpose:
- Model definitions for the offline diffusion policy.

What it contains:
- `ActionDiffusionTransformer`: predicts noise over an action chunk conditioned on recent observations.
- `GaussianDiffusion1D`: forward and reverse diffusion utilities for fixed-horizon action sequences.
- Sinusoidal timestep embeddings.

Model process:
1. Flatten the observation history into a conditioning vector.
2. Add Gaussian noise to future action chunks.
3. Condition a transformer on both timestep embedding and observation history.
4. Train the model to predict the added noise.

### `train_diffusion_policy.py`

Purpose:
- Offline training entry point for the pick-cube diffusion policy.

What it does:
- Loads a collected dataset.
- Splits episodes into train and validation partitions.
- Computes normalization statistics from the training split.
- Creates windowed PyTorch datasets.
- Trains the diffusion transformer with an MSE noise-prediction objective.
- Saves `latest.pt`, `best.pt`, and run metadata.

Training process:
1. Read `metadata.json` and all saved episode files.
2. Build normalized observation and action windows.
3. Sample a random diffusion timestep for each batch.
4. Corrupt action windows with Gaussian noise.
5. Predict the noise with the transformer.
6. Update the model with AdamW.
7. Periodically evaluate on the validation split and save checkpoints.

Typical use:
```bash
/home/dichen/anaconda3/envs/isaac_esl_project/bin/python train_diffusion_policy.py \
  --dataset_dir data/pick_cube_task_demos \
  --output_dir runs/diffusion_policy_pick_cube
```

### `play.py`

Purpose:
- Separate policy-playback script from another RL setup.

Status:
- This file is not integrated with the teleop or diffusion-policy pipeline added here.
- It depends on external modules that are not included in this repository.

Use it only if you already have the upstream environment that provides:
- `cli_args`
- `utils`
- `berkeley_humanoid`
- `rsl_rl`

### `simple_room_dump.txt`

Purpose:
- Reference dump of prim paths from the Isaac Sim `Simple_Room` scene.

## Dataset Format

The `pick_cube_task` collector currently saves low-dimensional demonstrations only.

Each episode file contains:
- `observations`: shape `(T, obs_dim)`
- `actions`: shape `(T, action_dim)`
- `rewards`: shape `(T,)`
- `terminated`: shape `(T,)`
- `truncated`: shape `(T,)`
- `success`: shape `(T,)`

The dataset root also contains:
- `metadata.json`: dataset schema and dimensions
- `episodes.jsonl`: one summary record per saved episode

## Requirements

This repository does not include a lockfile or packaged environment setup. The scripts assume you already have a working Isaac Sim / Isaac Lab Python environment.

At minimum, the teleop and diffusion-policy workflow expects:
- NVIDIA Isaac Sim
- Isaac Lab
- `pygame`
- `torch`
- an Xbox-compatible controller recognized by SDL / `pygame`

In this workspace, the working Python environment is:
```bash
/home/dichen/anaconda3/envs/isaac_esl_project/bin/python
```

## Notes

- `pick_cube_task` support is the first supported environment for the data-collection and diffusion-policy pipeline.
- The current dataset and trainer use low-dimensional policy observations, not camera images.
- The collector is designed for `--num_envs 1`.
- Workspace assets are loaded from Isaac Nucleus, not stored in this repository.
