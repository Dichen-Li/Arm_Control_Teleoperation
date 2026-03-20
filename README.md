# Arm_Control_Teleoperation

Small Isaac Lab scripts for controlling a Franka Panda arm with an Xbox controller in Isaac Sim.

The main entry point is `launch_franka_scene.py`, which launches either:

- a standalone Franka teleoperation scene in Isaac Sim
- the Isaac Lab pick-cube task, driven by the same Xbox controller inputs

The repo also contains `play.py`, a separate policy-playback script that appears to belong to a larger Isaac Lab / Berkeley Humanoid training setup.

## Screenshots

### Standalone Scene Teleop

![Standalone Franka teleoperation in Isaac Sim](simple_room.png)

### Pick Cube Task Teleop

![Franka pick cube task in Isaac Sim](pick_cube_task.png)

## Repository Contents

- `launch_franka_scene.py`: launches Isaac Sim, spawns a Franka Panda, reads Xbox controller input through `pygame`, and converts stick / trigger input into Cartesian end-effector motion plus gripper commands.
- `play.py`: loads and runs an RSL-RL checkpoint inside an Isaac Lab environment.
- `simple_room_dump.txt`: a text dump of prim paths from the Isaac Sim `Simple_Room` environment.

## Requirements

This repository does not include a lockfile or environment definition, so dependencies must already exist in your Isaac Sim / Isaac Lab Python environment.

At minimum, `launch_franka_scene.py` expects:

- NVIDIA Isaac Sim with Isaac Lab installed
- `omni.isaac.lab`
- `omni.isaac.lab_assets`
- `pygame`
- `torch`
- an Xbox-compatible controller recognized by SDL / `pygame`

`play.py` additionally depends on modules that are not included in this repo, such as:

- `cli_args`
- `utils`
- `berkeley_humanoid`
- `rsl_rl`

That means `play.py` is not standalone unless you run it inside the original upstream project layout.

## Main Script

`launch_franka_scene.py` supports two modes.

### 1. Standalone Scene Teleop

This mode spawns a Franka Panda in a workspace loaded from Isaac Nucleus.

Available workspaces:

- `simple_room`
- `grid`

Example:

```bash
python launch_franka_scene.py --mode scene --workspace simple_room
```

You can also offset the robot base:

```bash
python launch_franka_scene.py --mode scene --workspace simple_room --robot_position 0.5 0.0 0.0
```

### 2. Pick Cube Task Teleop

This mode loads the Isaac Lab lift / pick-cube task and maps Xbox input to the task action space.

Example:

```bash
python launch_franka_scene.py \
  --mode pick_cube_task \
  --task_env Isaac-Lift-Cube-Franka-IK-Abs-v0 \
  --task_num_envs 1
```

Useful task flags:

- `--task_success_threshold`: success distance threshold for the object goal
- `--task_metrics_interval`: how often task metrics are printed
- `--disable_fabric`: use USD I/O instead of Fabric

## Xbox Controls

The controller mapping is defined in `PygameXboxController`.

- Left stick: translate end effector in X/Y
- D-pad up/down: translate in Z
- Right stick: roll and pitch
- D-pad left/right: yaw
- Right trigger: increase speed
- Left trigger: reduce speed
- `A`: close gripper
- `B`: open gripper
- `Y`: reset to home pose

In pick-cube task mode, `Y` resets the task episode.

## Common Options

The teleop script exposes several runtime tuning flags:

- `--speed_base`
- `--speed_gain_rt`
- `--speed_gain_lt`
- `--speed_min`
- `--speed_max`
- `--v_max`
- `--w_max`
- `--dead_zone`
- `--open_gripper_pos`
- `--closed_gripper_pos`
- `--steps`

Example with custom speed tuning:

```bash
python launch_franka_scene.py \
  --mode scene \
  --workspace grid \
  --speed_base 2.5 \
  --speed_gain_rt 5.0 \
  --v_max 1.5 \
  --w_max 6.0
```

Because the script calls `AppLauncher.add_app_launcher_args(...)`, you can also pass standard Isaac Sim / Isaac Lab launcher arguments supported by your local installation.

## Notes

- The script removes user-site Python paths before importing Isaac Lab modules. This is likely intended to avoid package conflicts with Isaac Sim's bundled Python environment.
- `SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS=1` is enabled by default so controller input can still be received when the Isaac Sim window is not focused.
- Workspace assets are loaded from Isaac Nucleus, not from this repository.

## Running `play.py`

`play.py` is for replaying a trained RSL-RL policy in Isaac Lab. It expects a task name and either:

- a `--resume_path` pointing to a checkpoint, or
- a compatible experiment directory under `logs/rsl_rl/...`

Example shape:

```bash
python play.py --task <task-name> --resume_path /path/to/model.pt
```

This script will only work if the missing local modules and task packages are available in your environment.

## Limitations

- No packaged installation instructions are included in this repo.
- No tests are included in this repo.
- The scene and task assets are external to the repository.
