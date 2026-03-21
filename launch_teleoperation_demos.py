"""Launch a Franka teleoperation task in Isaac Sim using an Xbox controller."""

from __future__ import annotations

import argparse
import os
import sys

USER_SITE_MARKER = f"{os.sep}.local{os.sep}lib{os.sep}python"
sys.path = [path for path in sys.path if USER_SITE_MARKER not in path]
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")

from omni.isaac.lab.app import AppLauncher


parser = argparse.ArgumentParser(description="Xbox teleoperation for a Franka arm in Isaac Sim.")
parser.add_argument(
    "--environment",
    type=str,
    default="simple_room",
    choices=["simple_room", "pick_cube_task"],
    help="Environment to launch.",
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument(
    "--steps",
    type=int,
    default=0,
    help="Number of control-loop steps to run. Use 0 to run until the app closes.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


from task_environment import PygameXboxController, create_task


def should_stop(current_step: int) -> bool:
    return args_cli.steps > 0 and current_step >= args_cli.steps


def main() -> None:
    controller = PygameXboxController()
    task = create_task(args_cli.environment, args_cli.num_envs, device=args_cli.device)

    print(controller)
    task.setup()
    setup_message = task.get_setup_message()
    if setup_message is not None:
        print(setup_message)

    controller.reset()
    current_step = 0

    while simulation_app.is_running():
        if controller.consume_home_request():
            controller.reset()
            task.reset_home()
            print(task.get_reset_message())
            current_step += 1
            if should_stop(current_step):
                break
            continue

        command = task.get_command(controller)
        task.apply_command(command)
        current_step += 1

        metrics_message = task.get_metrics_message(current_step)
        if metrics_message is not None:
            print(metrics_message)
        if should_stop(current_step):
            break

    task.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
