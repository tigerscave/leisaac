import torch
from isaaclab.assets import Articulation, DeformableObject
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer


def package_grasped(
    env: ManagerBasedRLEnv | DirectRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("Package"),
    diff_threshold: float = 0.08,
    grasp_threshold: float = 0.60,
) -> torch.Tensor:
    """Check if the deformable package is grasped by the SO-101.

    Deformables have no rigid root; ``data.root_pos_w`` returns the mean nodal
    position, which is close enough to the bag's centroid for grasp detection.
    Threshold is looser than the chess task's 5 cm because the bag is bigger
    and the EE frame does not sit at its centroid when picked up.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    package: DeformableObject = env.scene[object_cfg.name]

    # DeformableObjectData.root_pos_w returns a plain torch.Tensor; the other
    # data buffers in this repo are Warp arrays that need `.torch`.
    package_pos = package.data.root_pos_w
    end_effector_pos = ee_frame.data.target_pos_w.torch[:, 1, :]
    pos_diff = torch.linalg.vector_norm(package_pos - end_effector_pos, dim=1)

    grasped = torch.logical_and(pos_diff < diff_threshold, robot.data.joint_pos.torch[:, -1] < grasp_threshold)
    return grasped
