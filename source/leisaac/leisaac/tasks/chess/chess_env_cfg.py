import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import schemas as sim_schemas
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
from isaaclab.sim.utils import bind_physics_material, clone, get_current_stage
from isaaclab.utils import configclass
from leisaac.assets.robots.lerobot import SO101_FOLLOWER_CFG
from leisaac.assets.scenes.kitchen import CHESS_CFG
from pxr import Usd, UsdGeom, UsdPhysics

from ..template import (
    SingleArmObservationsCfg,
    SingleArmTaskEnvCfg,
    SingleArmTaskSceneCfg,
    SingleArmTerminationsCfg,
)
from . import mdp


# Shared high-friction physics material for chess pieces. `friction_combine_mode="max"`
# forces the piece material to win over the SO-101 gripper's default (~0.5) so the
# effective grasp friction is 1.2 static / 1.0 dynamic regardless of the gripper cfg.
_PIECE_PHYS_MAT_PATH = "/World/PhysicsMaterials/chess_piece_material"
_PIECE_PHYS_MAT_CFG = sim_utils.RigidBodyMaterialCfg(
    static_friction=1.2,
    dynamic_friction=1.0,
    restitution=0.0,
    friction_combine_mode="max",
    restitution_combine_mode="min",
)


def _ensure_piece_material(stage) -> str:
    """Spawn the shared chess-piece physics material once and return its prim path."""
    if not stage.GetPrimAtPath(_PIECE_PHYS_MAT_PATH).IsValid():
        _PIECE_PHYS_MAT_CFG.func(_PIECE_PHYS_MAT_PATH, _PIECE_PHYS_MAT_CFG)
    return _PIECE_PHYS_MAT_PATH


@clone
def _spawn_chess_piece(prim_path, cfg, translation=None, orientation=None):
    """Spawn a chess-piece USD payload and apply UsdPhysics APIs at runtime.

    The NVIDIA ArchVis chess piece USDs contain only geometry (no
    ``PhysicsRigidBodyAPI``), so IsaacLab's default ``spawn_from_usd`` cannot
    activate them as rigid bodies: :func:`modify_rigid_body_properties` no-ops
    when the API is not already present. This wrapper first spawns the visuals
    without physics, then applies ``RigidBodyAPI`` + ``MassAPI`` at the wrapping
    Xform and ``CollisionAPI`` + ``MeshCollisionAPI`` (convex decomposition) on
    every descendant Mesh, binds the shared high-friction physics material to
    each collider, then replays the ``modify_*`` calls to write the property
    values authored on the cfg. Convex decomposition (vs. convex hull) is
    required for slender-necked pieces (pawn/bishop/queen) — the hull inflates
    the neck into a solid cone and causes contact chatter under the fingers.
    """
    rigid_props = cfg.rigid_props
    mass_props = cfg.mass_props
    coll_props = cfg.collision_props
    # Suppress the (no-op) modify_* passes inside spawn_from_usd; we want to
    # apply the APIs ourselves first so the subsequent modify_* passes hit.
    cfg.rigid_props = None
    cfg.mass_props = None
    cfg.collision_props = None
    try:
        prim = spawn_from_usd(prim_path, cfg, translation, orientation)
    finally:
        cfg.rigid_props = rigid_props
        cfg.mass_props = mass_props
        cfg.collision_props = coll_props

    stage = get_current_stage()
    top_prim = stage.GetPrimAtPath(prim_path)
    if not top_prim.IsValid():
        return prim

    if rigid_props is not None and not top_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI.Apply(top_prim)
    if mass_props is not None and not top_prim.HasAPI(UsdPhysics.MassAPI):
        UsdPhysics.MassAPI.Apply(top_prim)
    if coll_props is not None:
        material_path = _ensure_piece_material(stage)
        for descendant in Usd.PrimRange(top_prim):
            if descendant == top_prim or not descendant.IsA(UsdGeom.Mesh):
                continue
            if not descendant.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI.Apply(descendant)
            if not descendant.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI.Apply(descendant)
            UsdPhysics.MeshCollisionAPI(descendant).CreateApproximationAttr("convexDecomposition")
            bind_physics_material(descendant.GetPath(), material_path)

    if rigid_props is not None:
        sim_schemas.modify_rigid_body_properties(prim_path, rigid_props)
    if mass_props is not None:
        sim_schemas.modify_mass_properties(prim_path, mass_props)
    if coll_props is not None:
        sim_schemas.modify_collision_properties(prim_path, coll_props)

    return prim

# S3 payloads for the NVIDIA ArchVis chess piece meshes. These USDs are authored
# in centimeters, so the spawn-time scale of 0.01 is required to bring them into
# the stage's meter frame.
_CHESS_ASSETS_ROOT = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com"
    "/Assets/ArchVis/Residential/Entertainment/Games/ChessSet"
)
_PIECE_USD = {
    "Chess_Rook": f"{_CHESS_ASSETS_ROOT}/Chess_Rook.usd",
    "Chess_Knight": f"{_CHESS_ASSETS_ROOT}/Chess_Knight.usd",
    "Chess_Bishop": f"{_CHESS_ASSETS_ROOT}/Chess_Bishop.usd",
    "Chess_Queen": f"{_CHESS_ASSETS_ROOT}/Chess_Queen.usd",
    "Chess_King": f"{_CHESS_ASSETS_ROOT}/Chess_King.usd",
    "Chess_Pawn": f"{_CHESS_ASSETS_ROOT}/Chess_Pawn.usd",
}

# Board world pose is fixed in chess_scene.usda. Playing area starts at
# (board_center - playing_extent / 2) after asymmetric borders.
_BOARD_CX = 2.198941303691494
_BOARD_CY = 1.2245854778215508
_TABLE_TOP_Z = 0.7620000243186951  # table top surface (pieces sit here at start)
_BOARD_TOP_Z = _TABLE_TOP_Z + 0.028  # slab top surface (goal squares live here)
_SQ_W = 0.036375  # x-direction square width (m)
_SQ_L = 0.03950   # y-direction square length (m)
_PLAY_X_MIN = _BOARD_CX - 0.1455  # 30.5cm - 2*0.7cm border, halved
_PLAY_Y_MIN = _BOARD_CY - 0.158   # 35.0cm - 2*1.7cm border, halved

# Staging strip on the +Y side of the board. Board Y-edge sits at
# _BOARD_CY + 0.175; give ~7 cm clearance so pieces don't overlap the slab.
_STAGE_Y = _BOARD_CY + 0.245
_STAGE_X0 = _BOARD_CX - 0.135
_STAGE_DX = 0.045


def _square_world_xy(file_idx: int, rank_idx: int) -> tuple[float, float]:
    """World XY of the centre of a square. file_idx 0..7 = a..h, rank_idx 0..7 = 1..8."""
    return (
        _PLAY_X_MIN + (file_idx + 0.5) * _SQ_W,
        _PLAY_Y_MIN + (rank_idx + 0.5) * _SQ_L,
    )


def _stage_world_xy(slot: int) -> tuple[float, float]:
    """World XY of the staging position for slot 0..6 on the +Y side of the board."""
    return (_STAGE_X0 + slot * _STAGE_DX, _STAGE_Y)


def _piece_spawn(usd_path: str) -> sim_utils.UsdFileCfg:
    return sim_utils.UsdFileCfg(
        usd_path=usd_path,
        scale=(0.01, 0.01, 0.01),
        func=_spawn_chess_piece,
        # Piece jitter fix: bump velocity solver iterations (biggest lever for
        # resting-contact wobble on tall, small-footprint objects) and let PhysX
        # sleep the piece once nearly stationary. Mass raised to ~100 g so
        # gravity has more inertia to fight the convex-hull contact noise.
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=4,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.1),  # ~100 g wooden piece
        # Shrink the PhysX offsets from the ~2 cm / 0.5 mm scene defaults so
        # the piece rests flush against the gripper fingertips at grasp time.
        # PhysX requires contact_offset > rest_offset (and >= 2*rest_offset).
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=True,
            contact_offset=0.001,
            rest_offset=0.0,
        ),
    )


def _rigid_piece(usd_path: str, x: float, y: float, z: float = _TABLE_TOP_Z) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + usd_path.rsplit("/", 1)[-1].split(".")[0],
        spawn=_piece_spawn(usd_path),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, z)),
    )


@configclass
class ChessSceneCfg(SingleArmTaskSceneCfg):
    """Scene configuration for the chess piece placement task."""

    scene: AssetBaseCfg = CHESS_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")

    # Position and orient the SO-101 to match the pose baked into chess_scene.usda.
    robot = SO101_FOLLOWER_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=SO101_FOLLOWER_CFG.init_state.replace(
            pos=(1.88418, 1.27, 0.7362),
            rot=(0.0, 0.0, 0.7071068, 0.7071068),
        ),
    )

    # Seven pieces start staged on the +Y side of the board (off-board on the
    # table). The task is to pick each up and place it on its target square.
    Chess_Rook: RigidObjectCfg = _rigid_piece(_PIECE_USD["Chess_Rook"], *_stage_world_xy(0))
    Chess_Knight: RigidObjectCfg = _rigid_piece(_PIECE_USD["Chess_Knight"], *_stage_world_xy(1))
    Chess_Bishop: RigidObjectCfg = _rigid_piece(_PIECE_USD["Chess_Bishop"], *_stage_world_xy(2))
    Chess_Queen: RigidObjectCfg = _rigid_piece(_PIECE_USD["Chess_Queen"], *_stage_world_xy(3))
    Chess_King: RigidObjectCfg = _rigid_piece(_PIECE_USD["Chess_King"], *_stage_world_xy(4))
    Chess_Pawn: RigidObjectCfg = _rigid_piece(_PIECE_USD["Chess_Pawn"], *_stage_world_xy(5))
    # Second pawn spawned from the same USD but under a distinct prim name.
    Chess_Pawn_01: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Chess_Pawn_01",
        spawn=_piece_spawn(_PIECE_USD["Chess_Pawn"]),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(*_stage_world_xy(6), _TABLE_TOP_Z),
        ),
    )


@configclass
class ObservationsCfg(SingleArmObservationsCfg):
    """Chess observations: template policy group + subtask group per piece."""

    @configclass
    class SubtaskCfg(ObsGroup):
        """One `piece_grasped` observation per piece for downstream mimic / policy hooks."""

        pick_rook = ObsTerm(func=mdp.piece_grasped, params={"object_cfg": SceneEntityCfg("Chess_Rook")})
        pick_knight = ObsTerm(func=mdp.piece_grasped, params={"object_cfg": SceneEntityCfg("Chess_Knight")})
        pick_bishop = ObsTerm(func=mdp.piece_grasped, params={"object_cfg": SceneEntityCfg("Chess_Bishop")})
        pick_queen = ObsTerm(func=mdp.piece_grasped, params={"object_cfg": SceneEntityCfg("Chess_Queen")})
        pick_king = ObsTerm(func=mdp.piece_grasped, params={"object_cfg": SceneEntityCfg("Chess_King")})
        pick_pawn = ObsTerm(func=mdp.piece_grasped, params={"object_cfg": SceneEntityCfg("Chess_Pawn")})
        pick_pawn_01 = ObsTerm(func=mdp.piece_grasped, params={"object_cfg": SceneEntityCfg("Chess_Pawn_01")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    subtask_terms: SubtaskCfg = SubtaskCfg()


@configclass
class TerminationsCfg(SingleArmTerminationsCfg):
    success = DoneTerm(func=mdp.task_done)


@configclass
class ChessEnvCfg(SingleArmTaskEnvCfg):
    """Configuration for the chess piece placement environment."""

    scene: ChessSceneCfg = ChessSceneCfg(env_spacing=8.0)

    observations: ObservationsCfg = ObservationsCfg()

    terminations: TerminationsCfg = TerminationsCfg()

    task_description: str = "Pick chess pieces from the staging area beside the board and place them on their target squares."

    def __post_init__(self) -> None:
        super().__post_init__()
        # Chess pieces are tall and small-footprint; contact resolution at the
        # default 60 Hz physics rate is the dominant source of remaining grasp
        # jitter. Run PhysX at 240 Hz while keeping the 60 Hz control tick.
        self.sim.dt = 1.0 / 240.0
        self.decimation = 4
