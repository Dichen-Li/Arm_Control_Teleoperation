"""Launch a Franka scene in Isaac Sim and execute a predefined trajectory."""

import argparse
import os
import sys

from omni.isaac.lab.app import AppLauncher


USER_SITE_MARKER = f"{os.sep}.local{os.sep}lib{os.sep}python"
sys.path = [path for path in sys.path if USER_SITE_MARKER not in path]


parser = argparse.ArgumentParser(description="Launch a Franka scene in Isaac Sim.")
parser.add_argument(
    "--workspace",
    type=str,
    default="simple_room",
    choices=["simple_room", "grid"],
    help="Workspace asset to load.",
)
parser.add_argument(
    "--robot_position",
    type=float,
    nargs=3,
    default=[0.0, 0.0, 0.0],
    metavar=("X", "Y", "Z"),
    help="World position for the Franka base.",
)
parser.add_argument(
    "--trajectory",
    type=str,
    default="wave",
    choices=["wave", "reach"],
    help="Predefined Franka joint-space trajectory to execute.",
)
parser.add_argument(
    "--segment_duration",
    type=float,
    default=1.5,
    help="Duration in seconds for each trajectory segment.",
)
parser.add_argument(
    "--loop_trajectory",
    action="store_true",
    default=False,
    help="Loop the predefined trajectory instead of holding the final pose.",
)
parser.add_argument(
    "--steps",
    type=int,
    default=0,
    help="Number of simulation steps to run. Use 0 to keep running until the app is closed.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import numpy as np
from omni.isaac.core.robots import Robot
from omni.isaac.core.utils.nucleus import get_assets_root_path
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core.utils.types import ArticulationAction
from omni.isaac.core.utils.viewports import set_camera_view
from omni.isaac.core.world import World
from pxr import Gf, Sdf, UsdLux


ROBOT_USD_RELATIVE_PATH = "Isaac/Robots/Franka/franka.usd"
WORKSPACE_USD_RELATIVE_PATHS = {
    "simple_room": "Isaac/Environments/Simple_Room/simple_room.usd",
    "grid": "Isaac/Environments/Grid/default_environment.usd",
}
ROBOT_PRIM_PATH = "/World/Franka"


def add_lighting(stage) -> None:
    """Add a dome light to keep the scene readable in simple setups."""
    light = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    light.CreateIntensityAttr(1500.0)
    light.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))


TRAJECTORY_WAYPOINTS = {
    "wave": [
        np.array([0.00, -0.75, 0.00, -2.10, 0.00, 1.60, 0.75, 0.04, 0.04], dtype=np.float32),
        np.array([0.35, -0.95, -0.20, -2.05, 0.10, 1.80, 1.10, 0.04, 0.04], dtype=np.float32),
        np.array([-0.35, -0.95, 0.20, -2.05, -0.10, 1.80, 0.45, 0.04, 0.04], dtype=np.float32),
        np.array([0.35, -0.95, -0.20, -2.05, 0.10, 1.80, 1.10, 0.04, 0.04], dtype=np.float32),
        np.array([0.00, -0.75, 0.00, -2.10, 0.00, 1.60, 0.75, 0.04, 0.04], dtype=np.float32),
    ],
    "reach": [
        np.array([0.00, -0.75, 0.00, -2.10, 0.00, 1.60, 0.75, 0.04, 0.04], dtype=np.float32),
        np.array([0.15, -0.60, -0.10, -1.80, 0.00, 1.35, 0.90, 0.04, 0.04], dtype=np.float32),
        np.array([0.35, -0.45, -0.15, -1.55, 0.05, 1.15, 1.00, 0.04, 0.04], dtype=np.float32),
        np.array([0.10, -0.65, 0.10, -1.95, -0.05, 1.45, 0.70, 0.04, 0.04], dtype=np.float32),
        np.array([0.00, -0.75, 0.00, -2.10, 0.00, 1.60, 0.75, 0.04, 0.04], dtype=np.float32),
    ],
}


def build_trajectory(waypoints: list[np.ndarray], segment_duration: float, physics_dt: float) -> list[np.ndarray]:
    """Linearly interpolate joint-space waypoints into per-step targets."""
    steps_per_segment = max(1, int(round(segment_duration / physics_dt)))
    trajectory = []
    for start, end in zip(waypoints[:-1], waypoints[1:]):
        for alpha in np.linspace(0.0, 1.0, steps_per_segment, endpoint=False, dtype=np.float32):
            trajectory.append((1.0 - alpha) * start + alpha * end)
    trajectory.append(waypoints[-1].copy())
    return trajectory


def build_scene() -> tuple[World, Robot]:
    """Create the world, load the workspace, and add a controllable Franka articulation."""
    world = World(stage_units_in_meters=1.0)
    add_lighting(world.stage)

    assets_root_path = get_assets_root_path()
    if assets_root_path is None:
        raise RuntimeError(
            "Isaac Sim assets root could not be resolved. Make sure the Isaac Sim assets are available "
            "to this environment before running the script."
        )

    workspace_usd_path = f"{assets_root_path}/{WORKSPACE_USD_RELATIVE_PATHS[args_cli.workspace]}"
    add_reference_to_stage(usd_path=workspace_usd_path, prim_path="/World/Workspace")

    robot_usd_path = f"{assets_root_path}/{ROBOT_USD_RELATIVE_PATH}"
    add_reference_to_stage(usd_path=robot_usd_path, prim_path=ROBOT_PRIM_PATH)

    franka = world.scene.add(
        Robot(
            prim_path=ROBOT_PRIM_PATH,
            name="franka",
            position=np.array(args_cli.robot_position, dtype=np.float32),
        )
    )

    if not args_cli.headless:
        if args_cli.workspace == "simple_room":
            set_camera_view(
                eye=[2.2, -1.6, 1.6],
                target=[args_cli.robot_position[0], args_cli.robot_position[1], 0.7],
                camera_prim_path="/OmniverseKit_Persp",
            )
        else:
            set_camera_view(
                eye=[2.2, 1.8, 1.4],
                target=[0.0, 0.0, 0.6],
                camera_prim_path="/OmniverseKit_Persp",
            )

    world.reset()
    franka.initialize()
    return world, franka


def main() -> None:
    world, franka = build_scene()
    physics_dt = world.get_physics_dt()
    trajectory = build_trajectory(TRAJECTORY_WAYPOINTS[args_cli.trajectory], args_cli.segment_duration, physics_dt)

    current_step = 0
    trajectory_index = 0

    while simulation_app.is_running():
        if trajectory_index < len(trajectory):
            target = trajectory[trajectory_index]
            trajectory_index += 1
        else:
            target = trajectory[-1]
            if args_cli.loop_trajectory:
                trajectory_index = 0

        franka.apply_action(ArticulationAction(joint_positions=target))
        world.step(render=True)
        current_step += 1

        if args_cli.steps > 0 and current_step >= args_cli.steps:
            break


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
