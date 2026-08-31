import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer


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
