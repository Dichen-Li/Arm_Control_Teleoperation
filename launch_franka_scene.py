"""Launch a Franka teleoperation task in Isaac Sim using an Xbox controller."""

import argparse
import os
import sys
from abc import ABC, abstractmethod
from typing import Any

from omni.isaac.lab.app import AppLauncher


USER_SITE_MARKER = f"{os.sep}.local{os.sep}lib{os.sep}python"
sys.path = [path for path in sys.path if USER_SITE_MARKER not in path]
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")


SIMPLE_ROOM_USD_RELATIVE_PATH = "Environments/Simple_Room/simple_room.usd"
SCENE_ROBOT_POSITION = (0.0, 0.0, 0.0)
SCENE_DT = 0.01
SCENE_ENV_SPACING = 2.0

PICK_CUBE_TASK_ENV_ID = "Isaac-Lift-Cube-Franka-IK-Abs-v0"
PICK_CUBE_SUCCESS_THRESHOLD = 0.02
PICK_CUBE_METRICS_INTERVAL = 25

CONTROLLER_DEAD_ZONE = 0.1
SPEED_BASE = 3.5
SPEED_GAIN_RT = 6.5
SPEED_GAIN_LT = 2.5
SPEED_MIN = 0.5
SPEED_MAX = 10.0
V_MAX = 2.5
W_MAX = 9.0
OPEN_GRIPPER_POS = 0.04
CLOSED_GRIPPER_POS = 0.0


parser = argparse.ArgumentParser(description="Xbox teleoperation for a Franka arm in Isaac Sim.")
parser.add_argument(
    "--environment",
    type=str,
    default="simple_room",
    choices=["simple_room", "pick_cube_task"],
    help="Environment to launch.",
)
parser.add_argument(
    "--num_envs",
    type=int,
    default=1,
    help="Number of environments to simulate.",
)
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

    def __init__(self, dead_zone: float = CONTROLLER_DEAD_ZONE):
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
        msg += "	Speed up / down: RT / LT\n"
        msg += "	Translate X/Y: Left Stick\n"
        msg += "	Translate Z: D-Pad Up / Down\n"
        msg += "	Roll / Pitch: Right Stick X / Y\n"
        msg += "	Yaw: D-Pad Left / Right\n"
        msg += "	Close / Open gripper: A / B\n"
        msg += "	Reset to home pose: Y\n"
        return msg

    def reset(self) -> None:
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

        linear = torch.tensor([-left_y, left_x, hat_y], dtype=torch.float32)
        angular = torch.tensor([right_x, right_y, hat_x], dtype=torch.float32)

        linear = self._clamp_vector_norm(speed_scale * linear, V_MAX)
        angular = self._clamp_vector_norm(speed_scale * angular, W_MAX)
        twist = torch.cat([linear, angular], dim=0)
        return twist, self._close_gripper

    def _compute_speed_scale(self) -> float:
        rt = self._trigger(self.AXIS_RT)
        lt = self._trigger(self.AXIS_LT)
        scale = SPEED_BASE + SPEED_GAIN_RT * rt - SPEED_GAIN_LT * lt
        return float(max(SPEED_MIN, min(SPEED_MAX, scale)))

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


def build_home_joint_state(robot, finger_joint_ids) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the joint-space home state used when Y is pressed."""
    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    joint_pos[:, finger_joint_ids] = OPEN_GRIPPER_POS
    return joint_pos, joint_vel


def reset_robot_state(robot, joint_pos: torch.Tensor, joint_vel: torch.Tensor) -> None:
    """Reset the Franka to a cached home configuration."""
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.set_joint_position_target(joint_pos)
    robot.reset()


def sync_scene_state(sim, scene, sim_dt: float) -> None:
    """Flush a state change through the simulator and scene buffers."""
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim_dt)


def reset_robot_to_home(robot, finger_joint_ids, sim, scene, sim_dt: float, home_state=None) -> None:
    """Reset a Franka robot to its home state and sync the scene."""
    if home_state is None:
        home_state = build_home_joint_state(robot, finger_joint_ids)
    joint_pos, joint_vel = home_state
    reset_robot_state(robot, joint_pos, joint_vel)
    sync_scene_state(sim, scene, sim_dt)


def should_stop(current_step: int) -> bool:
    """Check whether the configured step budget has been reached."""
    return args_cli.steps > 0 and current_step >= args_cli.steps


def create_simple_room_scene(num_envs: int) -> tuple[sim_utils.SimulationContext, InteractiveScene]:
    """Create the simple-room simulation context and interactive scene."""
    sim_cfg = sim_utils.SimulationCfg(dt=SCENE_DT, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)

    scene_cfg = TeleopSceneCfg(num_envs=num_envs, env_spacing=SCENE_ENV_SPACING)
    scene_cfg.workspace.spawn.usd_path = f"{ISAAC_NUCLEUS_DIR}/{SIMPLE_ROOM_USD_RELATIVE_PATH}"
    scene_cfg.robot.init_state.pos = SCENE_ROBOT_POSITION
    scene = InteractiveScene(scene_cfg)

    sim.set_camera_view([2.2, -1.6, 1.6], [SCENE_ROBOT_POSITION[0], SCENE_ROBOT_POSITION[1], 0.7])
    sim.reset()
    return sim, scene


class TeleopTask(ABC):
    """Shared interface for teleoperated environments."""

    def __init__(self, num_envs: int):
        self.num_envs = num_envs

    @abstractmethod
    def setup(self) -> None:
        """Create the environment and prepare it for teleoperation."""

    @abstractmethod
    def reset_home(self) -> None:
        """Reset the robot state used when Y is pressed."""

    @abstractmethod
    def get_command(self, controller: PygameXboxController) -> Any:
        """Read controller input and convert it to a task-specific command."""

    @abstractmethod
    def apply_command(self, command: Any) -> None:
        """Apply a task-specific command to the environment."""

    def get_metrics_message(self, step_count: int) -> str | None:
        """Return a metrics string for the current step, if any."""
        return None

    def get_setup_message(self) -> str | None:
        """Return a setup message for the task, if any."""
        return None

    def get_reset_message(self) -> str:
        """Return the message printed after a Y reset."""
        return "Reset robot to home pose."

    def close(self) -> None:
        """Release task resources."""


class SimpleRoomTask(TeleopTask):
    """Standalone Franka teleoperation inside the Isaac Sim simple room."""

    def setup(self) -> None:
        self.sim, self.scene = create_simple_room_scene(self.num_envs)
        self.robot = self.scene["robot"]

        self.robot_entity_cfg = SceneEntityCfg("robot", joint_names=["panda_joint.*"], body_names=["panda_hand"])
        self.robot_entity_cfg.resolve(self.scene)
        self.arm_joint_ids = self.robot_entity_cfg.joint_ids
        self.finger_joint_ids = self.robot.find_joints("panda_finger_joint.*")[0]
        self.home_state = build_home_joint_state(self.robot, self.finger_joint_ids)
        self.ee_jacobi_idx = (
            self.robot_entity_cfg.body_ids[0] - 1 if self.robot.is_fixed_base else self.robot_entity_cfg.body_ids[0]
        )

        diff_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls")
        self.diff_ik_controller = DifferentialIKController(diff_ik_cfg, num_envs=self.scene.num_envs, device=self.sim.device)
        self.sim_dt = self.sim.get_physics_dt()
        self.reset_home()

    def reset_home(self) -> None:
        self.diff_ik_controller.reset()
        reset_robot_to_home(
            self.robot,
            self.finger_joint_ids,
            self.sim,
            self.scene,
            self.sim_dt,
            self.home_state,
        )

    def get_command(self, controller: PygameXboxController) -> tuple[torch.Tensor, bool]:
        return controller.advance()

    def apply_command(self, command: tuple[torch.Tensor, bool]) -> None:
        twist_local, close_gripper = command

        jacobian = self.robot.root_physx_view.get_jacobians()[:, self.ee_jacobi_idx, :, self.arm_joint_ids]
        ee_pose_w = self.robot.data.body_state_w[:, self.robot_entity_cfg.body_ids[0], 0:7]
        root_pose_w = self.robot.data.root_state_w[:, 0:7]
        joint_pos = self.robot.data.joint_pos[:, self.arm_joint_ids]

        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            ee_pose_w[:, 0:3],
            ee_pose_w[:, 3:7],
        )
        twist_local = twist_local.to(device=self.sim.device, dtype=torch.float32).unsqueeze(0).repeat(self.scene.num_envs, 1)
        linear_cmd_b = quat_apply(ee_quat_b, twist_local[:, 0:3])
        angular_cmd_b = quat_apply(ee_quat_b, twist_local[:, 3:6])
        delta_pose = torch.cat([linear_cmd_b, angular_cmd_b], dim=1) * self.sim_dt
        self.diff_ik_controller.set_command(delta_pose, ee_pos_b, ee_quat_b)
        joint_pos_des = self.diff_ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)

        gripper_target = CLOSED_GRIPPER_POS if close_gripper else OPEN_GRIPPER_POS
        gripper_targets = torch.full(
            (self.scene.num_envs, len(self.finger_joint_ids)),
            gripper_target,
            device=self.sim.device,
            dtype=torch.float32,
        )

        self.robot.set_joint_position_target(joint_pos_des, joint_ids=self.arm_joint_ids)
        self.robot.set_joint_position_target(gripper_targets, joint_ids=self.finger_joint_ids)
        sync_scene_state(self.sim, self.scene, self.sim_dt)

    def get_setup_message(self) -> str:
        return f"Loaded environment simple_room with {self.scene.num_envs} env(s)."


class PickCubeTask(TeleopTask):
    """Isaac Lab pick-cube teleoperation task."""

    def setup(self) -> None:
        import gymnasium as gym

        import omni.isaac.lab_tasks  # noqa: F401
        import omni.isaac.lab_tasks.manager_based.manipulation.lift.mdp as lift_mdp
        from omni.isaac.lab.managers import TerminationTermCfg as DoneTerm
        from omni.isaac.lab_tasks.utils import parse_env_cfg

        env_cfg = parse_env_cfg(
            PICK_CUBE_TASK_ENV_ID,
            device=args_cli.device,
            num_envs=self.num_envs,
            use_fabric=True,
        )
        env_cfg.terminations.time_out = None
        env_cfg.terminations.object_reached_goal = DoneTerm(
            func=lift_mdp.object_reached_goal,
            params={"command_name": "object_pose", "threshold": PICK_CUBE_SUCCESS_THRESHOLD},
        )

        self.env = gym.make(PICK_CUBE_TASK_ENV_ID, cfg=env_cfg)
        self.env.reset()
        self.task_env = self.env.unwrapped
        self.robot = self.task_env.scene["robot"]
        self.finger_joint_ids = self.robot.find_joints("panda_finger_joint.*")[0]
        self.home_state = build_home_joint_state(self.robot, self.finger_joint_ids)
        self.sim_dt = env_cfg.sim.dt * env_cfg.decimation
        self.last_rewards: torch.Tensor | None = None

    def reset_home(self) -> None:
        with torch.inference_mode():
            env_ids = torch.arange(self.task_env.num_envs, dtype=torch.int64, device=self.task_env.device)
            arm_action_term = self.task_env.action_manager.get_term("arm_action")
            arm_action_term.reset(env_ids)
            if hasattr(arm_action_term, "_ik_controller"):
                arm_action_term._ik_controller.reset()
            reset_robot_to_home(
                self.robot,
                self.finger_joint_ids,
                self.task_env.sim,
                self.task_env.scene,
                self.task_env.physics_dt,
                self.home_state,
            )

    def get_command(self, controller: PygameXboxController) -> torch.Tensor:
        ee_position, ee_orientation = self._get_ik_frame_pose()
        twist_local, close_gripper = controller.advance()
        twist_local = twist_local.to(device=self.task_env.device, dtype=torch.float32).unsqueeze(0).repeat(self.task_env.num_envs, 1)

        linear_cmd = quat_apply(ee_orientation, twist_local[:, 0:3])
        angular_cmd = quat_apply(ee_orientation, twist_local[:, 3:6])
        delta_pose = torch.cat([linear_cmd, angular_cmd], dim=1) * self.sim_dt
        desired_position, desired_orientation = apply_delta_pose(ee_position, ee_orientation, delta_pose)

        actions = torch.zeros((self.task_env.num_envs, 8), dtype=torch.float32, device=self.task_env.device)
        actions[:, 0:3] = desired_position
        actions[:, 3:7] = desired_orientation
        actions[:, 7] = -1.0 if close_gripper else 1.0
        return actions

    def apply_command(self, command: torch.Tensor) -> None:
        with torch.inference_mode():
            step_result = self.env.step(command)
        if len(step_result) == 4:
            _, rewards, _, _ = step_result
        else:
            _, rewards, _, _, _ = step_result
        self.last_rewards = rewards

    def get_metrics_message(self, step_count: int) -> str | None:
        if self.last_rewards is None or step_count % PICK_CUBE_METRICS_INTERVAL != 0:
            return None

        command_term = self.task_env.command_manager.get_term("object_pose")
        success = self.task_env.termination_manager.get_term("object_reached_goal").float()
        position_error = command_term.metrics.get("position_error")
        orientation_error = command_term.metrics.get("orientation_error")

        reward_mean = self.last_rewards.float().mean().item()
        success_rate = success.mean().item()
        msg = f"[pick_cube_task] step={step_count} reward_mean={reward_mean:.4f} success_rate={success_rate:.3f}"
        if position_error is not None:
            msg += f" position_error={position_error.mean().item():.4f}"
        if orientation_error is not None:
            msg += f" orientation_error={orientation_error.mean().item():.4f}"
        return msg

    def get_setup_message(self) -> str:
        return (
            f"Loaded environment pick_cube_task with {self.task_env.num_envs} env(s). "
            f"Success threshold: {PICK_CUBE_SUCCESS_THRESHOLD:.3f}"
        )

    def close(self) -> None:
        self.env.close()

    def _get_ik_frame_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        arm_action_term = self.task_env.action_manager.get_term("arm_action")
        ee_position, ee_orientation = arm_action_term._compute_frame_pose()
        return ee_position.clone(), ee_orientation.clone()


TASK_TYPES = {
    "simple_room": SimpleRoomTask,
    "pick_cube_task": PickCubeTask,
}


def create_task(environment: str, num_envs: int) -> TeleopTask:
    """Create the requested teleoperation task."""
    return TASK_TYPES[environment](num_envs)


def main() -> None:
    controller = PygameXboxController()
    task = create_task(args_cli.environment, args_cli.num_envs)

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
