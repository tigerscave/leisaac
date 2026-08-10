from __future__ import annotations

import torch
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from leisaac.utils.robot_utils import is_so101_at_rest_pose


def task_done(env: ManagerBasedRLEnv | DirectRLEnv) -> torch.Tensor:
    """Terminate when the SO-101 arm returns to its rest pose.

    Success in the chess task is user-defined during teleop: the operator places
    the pieces and returns the arm to rest to signal completion. This mirrors the
    single-arm task pattern used elsewhere in leisaac.
    """
    joint_pos = env.scene["robot"].data.joint_pos.torch
    joint_names = env.scene["robot"].data.joint_names
    return is_so101_at_rest_pose(joint_pos, joint_names)
