"""Collect pick-cube teleoperation demonstrations for offline policy training."""

from __future__ import annotations

import argparse
import os
import sys

USER_SITE_MARKER = f"{os.sep}.local{os.sep}lib{os.sep}python"
sys.path = [path for path in sys.path if USER_SITE_MARKER not in path]
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")

from omni.isaac.lab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect teleoperation demonstrations for the Isaac Lab pick-cube task.")
parser.add_argument("--dataset_dir", type=str, default="data/pick_cube_task_demos", help="Directory for saved demos.")
parser.add_argument("--max_episodes", type=int, default=0, help="Maximum number of saved episodes. Use 0 for unlimited.")
parser.add_argument(
    "--max_episode_steps",
    type=int,
    default=0,
    help="Manual episode length cap. Use 0 to disable and rely on teleop reset or task success.",
)
parser.add_argument("--min_episode_steps", type=int, default=8, help="Discard saved episodes shorter than this.")
parser.add_argument(
    "--success_only",
    action="store_true",
    help="Only keep episodes whose final step hits the pick-cube success termination.",
)
parser.add_argument(
    "--steps",
    type=int,
    default=0,
    help="Maximum number of control-loop steps to run. Use 0 to run until the app closes.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
from task_environment import PICK_CUBE_TASK_ENV_ID, PickCubeTask, PygameXboxController
from pick_cube_dataset import EpisodeBuffer, PickCubeDatasetWriter


def should_stop(step_count: int) -> bool:
    return args_cli.steps > 0 and step_count >= args_cli.steps


def to_numpy_row(tensor) -> np.ndarray:
    array = tensor.detach().cpu().numpy()
    return array[0].copy()


def describe_summary(summary) -> str:
    if summary.saved:
        return (
            f"Saved episode {summary.episode_index:06d} "
            f"(steps={summary.steps}, success={summary.success}) to {summary.path}"
        )
    return f"Discarded episode (steps={summary.steps}, success={summary.success}, reason={summary.reason})"


def main() -> None:
    controller = PygameXboxController()
    task = PickCubeTask(num_envs=1, device=args_cli.device)

    print(controller)
    print("Collector controls: Y saves and resets the episode. X discards and resets the episode.")

    task.setup()
    setup_message = task.get_setup_message()
    if setup_message is not None:
        print(setup_message)

    observation = task.get_current_observation()
    if observation is None:
        raise RuntimeError("PickCubeTask did not expose a current observation.")

    writer = PickCubeDatasetWriter(
        dataset_dir=args_cli.dataset_dir,
        observation_dim=int(observation.shape[-1]),
        action_dim=8,
        min_episode_steps=args_cli.min_episode_steps,
        success_only=args_cli.success_only,
        env_id=PICK_CUBE_TASK_ENV_ID,
    )
    print(f"Writing demonstrations to {writer.dataset_dir}")

    controller.reset()
    current_episode = EpisodeBuffer()
    current_step = 0

    while simulation_app.is_running():
        if controller.consume_discard_request():
            current_episode = EpisodeBuffer()
            task.reset_episode()
            controller.reset()
            print("Discarded current in-memory episode and reset the environment.")
            continue

        if controller.consume_home_request():
            summary = writer.write_episode(current_episode, reason="manual_save")
            print(describe_summary(summary))
            current_episode = EpisodeBuffer()
            task.reset_episode()
            controller.reset()
            if args_cli.max_episodes > 0 and writer.saved_episode_count >= args_cli.max_episodes:
                break
            continue

        observation = task.get_current_observation()
        if observation is None:
            raise RuntimeError("PickCubeTask did not expose a current observation.")

        action = task.get_command(controller)
        step_result = task.apply_command(action)
        if step_result is None:
            raise RuntimeError("PickCubeTask did not return a step result.")

        success = task.get_success_tensor()
        if success is None:
            raise RuntimeError("PickCubeTask did not expose a success tensor.")

        current_episode.add_step(
            observation=to_numpy_row(observation),
            action=to_numpy_row(action),
            reward=to_numpy_row(step_result.reward.unsqueeze(-1)),
            terminated=to_numpy_row(step_result.terminated.unsqueeze(-1)),
            truncated=to_numpy_row(step_result.truncated.unsqueeze(-1)),
            success=to_numpy_row(success.unsqueeze(-1)),
        )
        current_step += 1

        episode_done = bool(step_result.terminated[0].item() or step_result.truncated[0].item())
        if args_cli.max_episode_steps > 0 and current_episode.steps >= args_cli.max_episode_steps:
            episode_done = True

        if episode_done:
            reason = "env_done"
            if args_cli.max_episode_steps > 0 and current_episode.steps >= args_cli.max_episode_steps:
                reason = "max_episode_steps"
                task.reset_episode()
            summary = writer.write_episode(current_episode, reason=reason)
            print(describe_summary(summary))
            current_episode = EpisodeBuffer()
            if args_cli.max_episodes > 0 and writer.saved_episode_count >= args_cli.max_episodes:
                break

        metrics_message = task.get_metrics_message(current_step)
        if metrics_message is not None:
            print(metrics_message)
        if should_stop(current_step):
            break

    if current_episode.steps > 0:
        summary = writer.write_episode(current_episode, reason="shutdown")
        print(describe_summary(summary))

    task.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
