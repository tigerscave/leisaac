import torch
from isaaclab.assets import Articulation, DeformableObject, RigidObject
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer


def deformable_pillow_grasped(
    env: ManagerBasedRLEnv | DirectRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("Pillow_01"),
    diff_threshold: float = 0.08,
    grasp_threshold: float = 0.60,
) -> torch.Tensor:
    """Check if the deformable pillow is grasped by the SO-101.

    Deformables have no rigid root; ``data.root_pos_w`` returns the mean nodal
    position, close enough to the pillow's centroid for grasp detection.
    Uses a plain torch tensor (unlike the rigid variant which uses `.torch` on
    a Warp array).
    """
    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    pillow: DeformableObject = env.scene[object_cfg.name]

    pillow_pos = pillow.data.root_pos_w
    end_effector_pos = ee_frame.data.target_pos_w.torch[:, 1, :]
    pos_diff = torch.linalg.vector_norm(pillow_pos - end_effector_pos, dim=1)

    grasped = torch.logical_and(pos_diff < diff_threshold, robot.data.joint_pos.torch[:, -1] < grasp_threshold)
    return grasped


def pillow_grasped(
    env: ManagerBasedRLEnv | DirectRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("Pillow_01"),
    diff_threshold: float = 0.08,
    grasp_threshold: float = 0.60,
) -> torch.Tensor:
    """Check if a pillow is grasped by the SO-101.

    Threshold is looser than the chess task's 5 cm because the pillow is
    wider and the EE frame does not sit at its centroid when picked up.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    pillow: RigidObject = env.scene[object_cfg.name]

    pillow_pos = pillow.data.root_pos_w.torch
    end_effector_pos = ee_frame.data.target_pos_w.torch[:, 1, :]
    pos_diff = torch.linalg.vector_norm(pillow_pos - end_effector_pos, dim=1)

    grasped = torch.logical_and(pos_diff < diff_threshold, robot.data.joint_pos.torch[:, -1] < grasp_threshold)
    return grasped
