"""Launch a Franka scene in Isaac Sim and teleoperate the end effector with an Xbox controller via pygame."""

import argparse
import os
import sys

from omni.isaac.lab.app import AppLauncher


USER_SITE_MARKER = f"{os.sep}.local{os.sep}lib{os.sep}python"
sys.path = [path for path in sys.path if USER_SITE_MARKER not in path]
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")


parser = argparse.ArgumentParser(description="Xbox teleoperation for a Franka arm in Isaac Sim using pygame.")
parser.add_argument(
    "--mode",
    type=str,
    default="scene",
    choices=["scene", "pick_cube_task"],
    help="Run either the standalone teleop scene or the standard Isaac Lab pick cube task.",
)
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
    help="World position of the Franka base.",
)
parser.add_argument(
    "--task_env",
    type=str,
    default="Isaac-Lift-Cube-Franka-IK-Abs-v0",
    help="Gym task id to launch when --mode pick_cube_task is selected.",
)
parser.add_argument(
    "--task_num_envs",
    type=int,
    default=1,
    help="Number of environments to simulate for the pick cube task.",
)
parser.add_argument(
    "--task_success_threshold",
    type=float,
    default=0.02,
    help="Goal-distance threshold used for the pick cube success metric.",
)
parser.add_argument(
    "--task_metrics_interval",
    type=int,
    default=25,
    help="Print pick cube evaluation metrics every N simulation steps.",
)
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric and use USD I/O operations when launching the task environment.",
)
parser.add_argument(
    "--speed_base",
    type=float,
    default=3.5,
    help="Base speed scaling applied to the commanded Cartesian twist.",
)
parser.add_argument(
    "--speed_gain_rt",
    type=float,
    default=6.5,
    help="Additional speed scaling gain contributed by the right trigger.",
)
parser.add_argument(
    "--speed_gain_lt",
    type=float,
    default=2.5,
    help="Speed reduction gain contributed by the left trigger.",
)
parser.add_argument(
    "--speed_min",
    type=float,
    default=0.5,
    help="Minimum allowed speed scale.",
)
parser.add_argument(
    "--speed_max",
    type=float,
    default=10.0,
    help="Maximum allowed speed scale.",
)
parser.add_argument(
    "--v_max",
    type=float,
    default=2.5,
    help="Maximum Cartesian translation speed magnitude in m/s.",
)
parser.add_argument(
    "--w_max",
    type=float,
    default=9.0,
    help="Maximum Cartesian angular speed magnitude in rad/s.",
)
parser.add_argument(
    "--dead_zone",
    type=float,
    default=0.1,
    help="Deadzone applied to axes and triggers.",
)
parser.add_argument(
    "--open_gripper_pos",
    type=float,
    default=0.04,
    help="Finger joint target for the open gripper state.",
)
parser.add_argument(
    "--closed_gripper_pos",
    type=float,
    default=0.0,
    help="Finger joint target for the closed gripper state.",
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


import pygame
import torch

import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.assets import AssetBaseCfg
from omni.isaac.lab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from omni.isaac.lab.managers import SceneEntityCfg
from omni.isaac.lab.scene import InteractiveScene, InteractiveSceneCfg
from omni.isaac.lab.utils import configclass
from omni.isaac.lab.utils.assets import ISAAC_NUCLEUS_DIR
from omni.isaac.lab.utils.math import apply_delta_pose, quat_apply, subtract_frame_transforms
from omni.isaac.lab_assets import FRANKA_PANDA_HIGH_PD_CFG


WORKSPACE_USD_RELATIVE_PATHS = {
    "simple_room": "Environments/Simple_Room/simple_room.usd",
    "grid": "Environments/Grid/default_environment.usd",
}


class PygameXboxController:
    """Read an Xbox controller through pygame and expose a unified Cartesian twist command."""

    AXIS_LEFT_X = 0
    AXIS_LEFT_Y = 1
    AXIS_LT = 2
    AXIS_RIGHT_X = 3
    AXIS_RIGHT_Y = 4
    AXIS_RT = 5

    BUTTON_A = 0
    BUTTON_B = 1
    BUTTON_Y = 3
    BUTTON_LB = 4
    BUTTON_RB = 5

    def __init__(self, dead_zone: float = 0.1):
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No joystick detected by pygame. Connect the Xbox controller and try again.")

        self._joystick = pygame.joystick.Joystick(0)
        self._joystick.init()
        self.dead_zone = dead_zone
        self._close_gripper = False
        self._home_requested = False
        self._button_states: dict[int, bool] = {}

    def __del__(self):
        try:
            self._joystick.quit()
        except Exception:
            pass
        pygame.quit()

    def __str__(self) -> str:
        msg = f"Pygame Xbox Controller: {self._joystick.get_name()}\n"
        msg += "\tSpeed up / down: RT / LT\n"
        msg += "\tTranslate X/Y: Left Stick\n"
        msg += "\tTranslate Z: D-Pad Up / Down\n"
        msg += "\tRoll / Pitch: Right Stick X / Y\n"
        msg += "\tYaw: D-Pad Left / Right\n"
        msg += "\tClose / Open gripper: A / B\n"
        msg += "\tReset to home pose: Y\n"
        return msg

    def reset(self):
        self._close_gripper = False
        self._home_requested = False
        self._button_states.clear()
        pygame.event.pump()

    def consume_home_request(self) -> bool:
        requested = self._home_requested
        self._home_requested = False
        return requested

    def advance(self) -> tuple[torch.Tensor, bool]:
        pygame.event.pump()

        if self._button_pressed(self.BUTTON_A):
            self._close_gripper = True
        if self._button_pressed(self.BUTTON_B):
            self._close_gripper = False
        if self._button_pressed(self.BUTTON_Y):
            self._home_requested = True

        left_x = self._axis(self.AXIS_LEFT_X)
        left_y = self._axis(self.AXIS_LEFT_Y)
        right_x = self._axis(self.AXIS_RIGHT_X)
        right_y = self._axis(self.AXIS_RIGHT_Y)
        hat_x, hat_y = self._hat()

        speed_scale = self._compute_speed_scale()

        vx = -left_y
        vy = left_x
        vz = hat_y
        wx = -right_x
        wy = -right_y
        wz = hat_x

        linear = torch.tensor([vx, vy, vz], dtype=torch.float32)
        angular = torch.tensor([wx, wy, wz], dtype=torch.float32)

        linear = self._clamp_vector_norm(speed_scale * linear, args_cli.v_max)
        angular = self._clamp_vector_norm(speed_scale * angular, args_cli.w_max)
        twist = torch.cat([linear, angular], dim=0)
        return twist, self._close_gripper

    def _compute_speed_scale(self) -> float:
        rt = self._trigger(self.AXIS_RT)
        lt = self._trigger(self.AXIS_LT)
        scale = args_cli.speed_base + args_cli.speed_gain_rt * rt - args_cli.speed_gain_lt * lt
        return float(max(args_cli.speed_min, min(args_cli.speed_max, scale)))

    def _axis(self, axis_id: int) -> float:
        value = float(self._joystick.get_axis(axis_id))
        if abs(value) < self.dead_zone:
            return 0.0
        return value

    def _trigger(self, axis_id: int) -> float:
        raw = float(self._joystick.get_axis(axis_id))
        value = 0.5 * (raw + 1.0)
        if value < self.dead_zone:
            return 0.0
        return max(0.0, min(1.0, value))

    def _hat(self) -> tuple[float, float]:
        if self._joystick.get_numhats() == 0:
            return 0.0, 0.0
        hat_x, hat_y = self._joystick.get_hat(0)
        return float(hat_x), float(hat_y)

    def _button_pressed(self, button_id: int) -> bool:
        current = bool(self._joystick.get_button(button_id))
        previous = self._button_states.get(button_id, False)
        self._button_states[button_id] = current
        return current and not previous

    @staticmethod
    def _clamp_vector_norm(vector: torch.Tensor, max_norm: float) -> torch.Tensor:
        norm = torch.linalg.vector_norm(vector)
        if norm <= max_norm or norm <= 1.0e-8:
            return vector
        return vector * (max_norm / norm)


@configclass
class TeleopSceneCfg(InteractiveSceneCfg):
    """Single-robot scene for Franka end-effector teleoperation."""

    workspace = AssetBaseCfg(
        prim_path="/World/Workspace",
        spawn=sim_utils.UsdFileCfg(usd_path=""),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def create_scene() -> tuple[sim_utils.SimulationContext, InteractiveScene]:
    """Create the simulation context and interactive scene."""
    sim_cfg = sim_utils.SimulationCfg(dt=0.01, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)

    scene_cfg = TeleopSceneCfg(num_envs=1, env_spacing=2.0)
    scene_cfg.workspace.spawn.usd_path = f"{ISAAC_NUCLEUS_DIR}/{WORKSPACE_USD_RELATIVE_PATHS[args_cli.workspace]}"
    scene_cfg.robot.init_state.pos = tuple(args_cli.robot_position)
    scene = InteractiveScene(scene_cfg)

    if args_cli.workspace == "simple_room":
        sim.set_camera_view([2.2, -1.6, 1.6], [args_cli.robot_position[0], args_cli.robot_position[1], 0.7])
    else:
        sim.set_camera_view([2.2, 1.8, 1.4], [0.0, 0.0, 0.6])

    sim.reset()
    return sim, scene


def reset_robot_state(robot, finger_joint_ids) -> None:
    """Reset the Franka to its default joint configuration and open the gripper."""
    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    joint_pos[:, finger_joint_ids] = args_cli.open_gripper_pos
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.set_joint_position_target(joint_pos)
    robot.reset()


def _get_pick_cube_ik_frame_pose(env) -> tuple[torch.Tensor, torch.Tensor]:
    arm_action_term = env.unwrapped.action_manager.get_term("arm_action")
    ee_position, ee_orientation = arm_action_term._compute_frame_pose()
    return ee_position.clone(), ee_orientation.clone()


def _compute_pick_cube_task_action(env, teleop_interface, sim_dt: float) -> torch.Tensor:
    ee_position, ee_orientation = _get_pick_cube_ik_frame_pose(env)
    num_envs = ee_position.shape[0]

    twist_local, close_gripper = teleop_interface.advance()
    twist_local = twist_local.to(device=env.unwrapped.device, dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)

    linear_cmd = quat_apply(ee_orientation, twist_local[:, 0:3])
    angular_cmd = quat_apply(ee_orientation, twist_local[:, 3:6])
    delta_pose = torch.cat([linear_cmd, angular_cmd], dim=1) * sim_dt
    desired_position, desired_orientation = apply_delta_pose(ee_position, ee_orientation, delta_pose)

    actions = torch.zeros((num_envs, 8), dtype=torch.float32, device=env.unwrapped.device)
    actions[:, 0:3] = desired_position
    actions[:, 3:7] = desired_orientation
    actions[:, 7] = -1.0 if close_gripper else 1.0
    return actions


def _print_pick_cube_metrics(env, rewards: torch.Tensor, step_count: int) -> None:
    command_term = env.unwrapped.command_manager.get_term("object_pose")
    success = env.unwrapped.termination_manager.get_term("object_reached_goal").float()

    position_error = command_term.metrics.get("position_error")
    orientation_error = command_term.metrics.get("orientation_error")

    reward_mean = rewards.float().mean().item()
    success_rate = success.mean().item()
    metrics_msg = f"[pick_cube_task] step={step_count} reward_mean={reward_mean:.4f} success_rate={success_rate:.3f}"

    if position_error is not None:
        metrics_msg += f" position_error={position_error.mean().item():.4f}"
    if orientation_error is not None:
        metrics_msg += f" orientation_error={orientation_error.mean().item():.4f}"

    print(metrics_msg)


def run_scene_teleop() -> None:
    sim, scene = create_scene()
    robot = scene["robot"]

    teleop_interface = PygameXboxController(dead_zone=args_cli.dead_zone)
    print(teleop_interface)

    robot_entity_cfg = SceneEntityCfg("robot", joint_names=["panda_joint.*"], body_names=["panda_hand"])
    robot_entity_cfg.resolve(scene)
    arm_joint_ids = robot_entity_cfg.joint_ids
    finger_joint_ids = robot.find_joints("panda_finger_joint.*")[0]

    ee_jacobi_idx = robot_entity_cfg.body_ids[0] - 1 if robot.is_fixed_base else robot_entity_cfg.body_ids[0]

    diff_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls")
    diff_ik_controller = DifferentialIKController(diff_ik_cfg, num_envs=scene.num_envs, device=sim.device)

    teleop_interface.reset()
    reset_robot_state(robot, finger_joint_ids)
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim.get_physics_dt())

    current_step = 0
    sim_dt = sim.get_physics_dt()

    while simulation_app.is_running():
        if teleop_interface.consume_home_request():
            teleop_interface.reset()
            diff_ik_controller.reset()
            reset_robot_state(robot, finger_joint_ids)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)
            current_step += 1
            if args_cli.steps > 0 and current_step >= args_cli.steps:
                break
            continue

        twist_local, close_gripper = teleop_interface.advance()

        jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_joint_ids]
        ee_pose_w = robot.data.body_state_w[:, robot_entity_cfg.body_ids[0], 0:7]
        root_pose_w = robot.data.root_state_w[:, 0:7]
        joint_pos = robot.data.joint_pos[:, arm_joint_ids]

        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            ee_pose_w[:, 0:3],
            ee_pose_w[:, 3:7],
        )
        twist_local = twist_local.to(device=sim.device, dtype=torch.float32).unsqueeze(0)
        linear_cmd_b = quat_apply(ee_quat_b, twist_local[:, 0:3])
        angular_cmd_b = quat_apply(ee_quat_b, twist_local[:, 3:6])
        delta_pose = torch.cat([linear_cmd_b, angular_cmd_b], dim=1) * sim_dt
        diff_ik_controller.set_command(delta_pose, ee_pos_b, ee_quat_b)
        joint_pos_des = diff_ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)

        gripper_target = args_cli.closed_gripper_pos if close_gripper else args_cli.open_gripper_pos
        gripper_targets = torch.full(
            (scene.num_envs, len(finger_joint_ids)),
            gripper_target,
            device=sim.device,
            dtype=torch.float32,
        )

        robot.set_joint_position_target(joint_pos_des, joint_ids=arm_joint_ids)
        robot.set_joint_position_target(gripper_targets, joint_ids=finger_joint_ids)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)

        current_step += 1
        if args_cli.steps > 0 and current_step >= args_cli.steps:
            break


def run_pick_cube_task() -> None:
    import gymnasium as gym

    import omni.isaac.lab_tasks  # noqa: F401
    import omni.isaac.lab_tasks.manager_based.manipulation.lift.mdp as lift_mdp
    from omni.isaac.lab.managers import TerminationTermCfg as DoneTerm
    from omni.isaac.lab_tasks.utils import parse_env_cfg

    env_cfg = parse_env_cfg(
        args_cli.task_env,
        device=args_cli.device,
        num_envs=args_cli.task_num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    env_cfg.terminations.time_out = None
    env_cfg.terminations.object_reached_goal = DoneTerm(
        func=lift_mdp.object_reached_goal,
        params={"command_name": "object_pose", "threshold": args_cli.task_success_threshold},
    )

    env = gym.make(args_cli.task_env, cfg=env_cfg)
    env.reset()

    teleop_interface = PygameXboxController(dead_zone=args_cli.dead_zone)
    print(teleop_interface)
    print("Task mode note: Y resets the pick cube episode.")
    print(
        f"Loaded task {args_cli.task_env} with {env.unwrapped.num_envs} env(s). "
        f"Success threshold: {args_cli.task_success_threshold:.3f}"
    )

    current_step = 0
    metrics_interval = max(1, args_cli.task_metrics_interval)
    sim_dt = env_cfg.sim.dt * env_cfg.decimation

    while simulation_app.is_running():
        if teleop_interface.consume_home_request():
            teleop_interface.reset()
            env.reset()
            continue

        with torch.inference_mode():
            actions = _compute_pick_cube_task_action(env, teleop_interface, sim_dt)
            step_result = env.step(actions)
            if len(step_result) == 4:
                _, rewards, _, _ = step_result
            else:
                _, rewards, _, _, _ = step_result

        current_step += 1
        if current_step % metrics_interval == 0:
            _print_pick_cube_metrics(env, rewards, current_step)
        if args_cli.steps > 0 and current_step >= args_cli.steps:
            break

    env.close()


def main() -> None:
    if args_cli.mode == "pick_cube_task":
        run_pick_cube_task()
        return
    run_scene_teleop()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
