import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer


def piece_grasped(
    env: ManagerBasedRLEnv | DirectRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("Chess_Pawn"),
    diff_threshold: float = 0.05,
    grasp_threshold: float = 0.60,
) -> torch.Tensor:
    """Check if a chess piece is grasped by the specified robot."""
    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    piece: RigidObject = env.scene[object_cfg.name]

    piece_pos = piece.data.root_pos_w.torch
    end_effector_pos = ee_frame.data.target_pos_w.torch[:, 1, :]
    pos_diff = torch.linalg.vector_norm(piece_pos - end_effector_pos, dim=1)

    grasped = torch.logical_and(pos_diff < diff_threshold, robot.data.joint_pos.torch[:, -1] < grasp_threshold)

    return grasped


def piece_on_square(
    env: ManagerBasedRLEnv | DirectRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("Chess_Pawn"),
    target_xy: tuple[float, float] = (0.0, 0.0),
    xy_tolerance: float = 0.04,
    diff_threshold: float = 0.05,
    grasp_threshold: float = 0.60,
) -> torch.Tensor:
    """Check if a chess piece has been placed on a target square (env-relative XY)."""
    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    piece: RigidObject = env.scene[object_cfg.name]

    piece_x = piece.data.root_pos_w.torch[:, 0] - env.scene.env_origins[:, 0]
    piece_y = piece.data.root_pos_w.torch[:, 1] - env.scene.env_origins[:, 1]
    on_x = torch.logical_and(piece_x < target_xy[0] + xy_tolerance, piece_x > target_xy[0] - xy_tolerance)
    on_y = torch.logical_and(piece_y < target_xy[1] + xy_tolerance, piece_y > target_xy[1] - xy_tolerance)
    on_square = torch.logical_and(on_x, on_y)

    end_effector_pos = ee_frame.data.target_pos_w.torch[:, 1, :]
    pos_diff = torch.linalg.vector_norm(piece.data.root_pos_w.torch - end_effector_pos, dim=1)
    ee_near_piece = pos_diff < diff_threshold

    gripper_open = robot.data.joint_pos.torch[:, -1] > grasp_threshold

    placed = torch.logical_and(on_square, ee_near_piece)
    placed = torch.logical_and(placed, gripper_open)

    return placed
