from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from leisaac.assets.robots.lerobot import SO101_FOLLOWER_CFG
from leisaac.assets.scenes.kitchen import CHESS_CFG

from ..template import (
    SingleArmObservationsCfg,
    SingleArmTaskEnvCfg,
    SingleArmTaskSceneCfg,
    SingleArmTerminationsCfg,
)
from . import mdp


@configclass
class ChessSceneCfg(SingleArmTaskSceneCfg):
    """Scene configuration for the chess piece placement task."""

    scene: AssetBaseCfg = CHESS_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")

    # Position and orient the SO-101 to match the pose baked into chess_scene.usda.
    # Original quatd (w, x, y, z) = (0.7071, 0, 0, 0.7071) → XYZW in Isaac Lab 3.0 = (0, 0, 0.7071, 0.7071).
    robot = SO101_FOLLOWER_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=SO101_FOLLOWER_CFG.init_state.replace(
            pos=(1.7505, 1.0319, 0.7362),
            rot=(0.0, 0.0, 0.7071068, 0.7071068),
        ),
    )


@configclass
class ObservationsCfg(SingleArmObservationsCfg):
    """Observations reuse the single-arm template. Chess pieces are not registered as
    scene entities yet because the source USD authors them as pure Xforms with S3
    payload references and no RigidBodyAPI. When physics is added to the chess
    pieces in chess_scene.usda, extend this with per-piece subtask observations
    using mdp.piece_grasped / mdp.piece_on_square."""


@configclass
class TerminationsCfg(SingleArmTerminationsCfg):
    success = DoneTerm(func=mdp.task_done)


@configclass
class ChessEnvCfg(SingleArmTaskEnvCfg):
    """Configuration for the chess piece placement environment."""

    scene: ChessSceneCfg = ChessSceneCfg(env_spacing=8.0)

    observations: ObservationsCfg = ObservationsCfg()

    terminations: TerminationsCfg = TerminationsCfg()

    task_description: str = "Place chess pieces on the correct squares, then reset the arm to rest state."
