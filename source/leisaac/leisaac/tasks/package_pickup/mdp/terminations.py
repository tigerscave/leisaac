from __future__ import annotations

import torch
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from leisaac.utils.robot_utils import is_so101_at_rest_pose


def task_done(env: ManagerBasedRLEnv | DirectRLEnv) -> torch.Tensor:
    """Terminate when the SO-101 arm returns to its rest pose.

    Success is operator-defined during teleop: after moving the package
    to the target side of the table, return the arm to rest to signal done.
    """
    joint_pos = env.scene["robot"].data.joint_pos.torch
    joint_names = env.scene["robot"].data.joint_names
    return is_so101_at_rest_pose(joint_pos, joint_names)
