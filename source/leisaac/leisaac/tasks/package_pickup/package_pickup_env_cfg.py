import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
from isaaclab.sim.utils import bind_physics_material, clone, get_current_stage
from isaaclab.utils import configclass
from leisaac.assets.robots.lerobot import SO101_FOLLOWER_CFG
from leisaac.assets.scenes.kitchen import PACKAGE_PICKUP_CFG
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from ..template import (
    SingleArmObservationsCfg,
    SingleArmTaskEnvCfg,
    SingleArmTaskSceneCfg,
    SingleArmTerminationsCfg,
)
from . import mdp


# PhysX contact / rest offsets to force onto every collider under the arm.
# The arm's authored USD ships with default (~2 cm) contact offsets, and
# `modify_collision_properties` only touches the FIRST descendant with
# `UsdPhysics.CollisionAPI` (apply_nested stops on first success). That
# leaves the jaw + mount colliders with a huge visible gap.
_ARM_CONTACT_OFFSET = 0.0002
_ARM_REST_OFFSET = 0.0


@clone
def _spawn_so101_with_collision_fixes(prim_path, cfg, translation=None, orientation=None):
    """Spawn the SO-101 arm USD and force tight collision everywhere.

    Fixes two problems visible under teleop:
      (a) The jaw's authored collider has PhysX's default ~2 cm contact
          offset, producing a huge air gap between the fingertip and any
          object it "touches".
      (b) The `gripper_with_camera` mount payload has visible mesh geometry
          but no CollisionAPI, so soft objects phase straight through the
          camera housing.

    We walk every descendant Mesh under the arm's top prim, add
    CollisionAPI + MeshCollisionAPI (convex hull) where missing, then apply
    PhysxCollisionAPI on every collider and overwrite contactOffset /
    restOffset to the tight values above. Authored `physics:approximation`
    is left alone -- we only add one when none exists.
    """
    prim = spawn_from_usd(prim_path, cfg, translation, orientation)

    stage = get_current_stage()
    top_prim = stage.GetPrimAtPath(prim_path)
    if not top_prim.IsValid():
        return prim

    for descendant in Usd.PrimRange(top_prim):
        if not descendant.IsA(UsdGeom.Mesh):
            continue
        # Ensure basic collision APIs exist.
        if not descendant.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI.Apply(descendant)
        if not descendant.HasAPI(UsdPhysics.MeshCollisionAPI):
            UsdPhysics.MeshCollisionAPI.Apply(descendant)
            UsdPhysics.MeshCollisionAPI(descendant).CreateApproximationAttr("convexHull")
        # Make sure collision is on.
        collision_enabled_attr = descendant.GetAttribute("physics:collisionEnabled")
        if not collision_enabled_attr or not collision_enabled_attr.HasAuthoredValue():
            descendant.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(True)
        else:
            collision_enabled_attr.Set(True)
        # Force PhysxCollisionAPI so the physxCollision:* attrs are read.
        if "PhysxCollisionAPI" not in descendant.GetAppliedSchemas():
            descendant.AddAppliedSchema("PhysxCollisionAPI")
        descendant.CreateAttribute(
            "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
        ).Set(_ARM_CONTACT_OFFSET)
        descendant.CreateAttribute(
            "physxCollision:restOffset", Sdf.ValueTypeNames.Float
        ).Set(_ARM_REST_OFFSET)

    return prim


# Shared physics material for the pillows. High friction + zero restitution so
# the gripper doesn't slip on the convex-hull collider and the pillow doesn't
# bounce out of the tray. `friction_combine_mode="max"` forces this material's
# coefficient to win over the SO-101 gripper's default (~0.5).
_PILLOW_PHYS_MAT_PATH = "/World/PhysicsMaterials/pillow_material"
_PILLOW_PHYS_MAT_CFG = sim_utils.RigidBodyMaterialCfg(
    static_friction=1.4,
    dynamic_friction=1.2,
    restitution=0.0,
    friction_combine_mode="max",
    restitution_combine_mode="min",
)


def _ensure_pillow_material(stage) -> str:
    if not stage.GetPrimAtPath(_PILLOW_PHYS_MAT_PATH).IsValid():
        _PILLOW_PHYS_MAT_CFG.func(_PILLOW_PHYS_MAT_PATH, _PILLOW_PHYS_MAT_CFG)
    return _PILLOW_PHYS_MAT_PATH


def _set_collision_enabled(prim, enabled: bool) -> None:
    attr = prim.GetAttribute("physics:collisionEnabled")
    if not attr or not attr.HasAuthoredValue():
        prim.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(enabled)
    else:
        attr.Set(enabled)


# Pillow mass, in kg. Applied as `physics:mass` on the pillow Xform's MassAPI.
_PILLOW_MASS = 0.15
_TRAY_KEYWORD = "ServingTray"
_PILLOW_KEYWORD = "Pillow_"


@clone
def _spawn_scene_with_physics(prim_path, cfg, translation=None, orientation=None):
    """Spawn the task scene USDA and inject the physics scene.usda leaves out.

    The .usda is pure geometry (so it opens cleanly in the Isaac Sim GUI for
    layout editing). Two physics fixes get applied at runtime here:

      1. **Serving trays.** The ArchVis ServingTray payload ships with no
         CollisionAPI at all -- pillows would drop straight through. We add
         a triangle-mesh (concave) collider to every mesh under a
         `ServingTray*` prim; a convex-hull approximation would seal the
         tray shut.

      2. **Pillows.** Each `Pillow_XX` prim references a pure-geometry
         payload. We apply RigidBodyAPI + MassAPI on the Xform, then
         CollisionAPI + MeshCollisionAPI (convex hull) on the child Mesh,
         and bind a high-friction physics material so the gripper doesn't
         slip. Convex hull inflates the pillow slightly but is the only
         approximation that works on a dynamic rigid body (triangle-mesh
         colliders must be static).

    Note that rigid convex-hull pillows won't visibly deform under the
    gripper -- if you want a squishy pillow, the fix is a
    `DeformableObjectCfg`, not scene-level physics injection.
    """
    prim = spawn_from_usd(prim_path, cfg, translation, orientation)

    stage = get_current_stage()
    top_prim = stage.GetPrimAtPath(prim_path)
    if not top_prim.IsValid():
        return prim

    material_path = _ensure_pillow_material(stage)

    for descendant in Usd.PrimRange(top_prim):
        if descendant == top_prim:
            continue
        path_str = descendant.GetPath().pathString

        # (1) Serving trays: concave collider on every mesh underneath.
        if _TRAY_KEYWORD in path_str and descendant.IsA(UsdGeom.Mesh):
            if not descendant.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI.Apply(descendant)
            if not descendant.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI.Apply(descendant)
            UsdPhysics.MeshCollisionAPI(descendant).CreateApproximationAttr("none")
            _set_collision_enabled(descendant, True)
            continue

        # (2a) Pillow root: outer Xform directly under the scene prim,
        # named `Pillow_XX`. This is where the rigid body + mass live.
        if (
            descendant.GetName().startswith(_PILLOW_KEYWORD)
            and descendant.GetParent() == top_prim
        ):
            if not descendant.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI.Apply(descendant)
                # Bump PhysX iteration counts to damp convex-hull grasp jitter.
                descendant.CreateAttribute(
                    "physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int
                ).Set(16)
                descendant.CreateAttribute(
                    "physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int
                ).Set(4)
                descendant.CreateAttribute(
                    "physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float
                ).Set(0.005)
                descendant.CreateAttribute(
                    "physxRigidBody:stabilizationThreshold", Sdf.ValueTypeNames.Float
                ).Set(0.001)
            if not descendant.HasAPI(UsdPhysics.MassAPI):
                UsdPhysics.MassAPI.Apply(descendant)
                descendant.CreateAttribute("physics:mass", Sdf.ValueTypeNames.Float).Set(_PILLOW_MASS)
            continue

        # (2b) Pillow mesh: convex-hull collider + shared friction material.
        if _PILLOW_KEYWORD in path_str and descendant.IsA(UsdGeom.Mesh):
            if not descendant.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI.Apply(descendant)
            if not descendant.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI.Apply(descendant)
            UsdPhysics.MeshCollisionAPI(descendant).CreateApproximationAttr("convexHull")
            _set_collision_enabled(descendant, True)
            # Tight offsets so the pillow rests flush against the fingertips.
            if "PhysxCollisionAPI" not in descendant.GetAppliedSchemas():
                descendant.AddAppliedSchema("PhysxCollisionAPI")
            descendant.CreateAttribute(
                "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
            ).Set(0.001)
            descendant.CreateAttribute(
                "physxCollision:restOffset", Sdf.ValueTypeNames.Float
            ).Set(0.0)
            bind_physics_material(descendant.GetPath(), material_path)
            continue

    return prim


@configclass
class PackagePickupSceneCfg(SingleArmTaskSceneCfg):
    """Scene configuration for the pillow-into-tray pickup task.

    The pillows and serving trays live in `assets/scenes/chess/scene.usda`
    as pure geometry (drag them around in the Isaac Sim GUI to reposition).
    Rigid-body + collision + material physics is injected at spawn time by
    `_spawn_scene_with_physics` so the .usda stays a clean, GUI-friendly
    layout file.
    """

    scene: AssetBaseCfg = PACKAGE_PICKUP_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Scene",
        spawn=PACKAGE_PICKUP_CFG.spawn.replace(func=_spawn_scene_with_physics),
    )

    # Same SO-101 mount pose that worked for chess, plus a local spawn override
    # that walks every descendant collider and tightens contact / rest offsets
    # (see _spawn_so101_with_collision_fixes above). Uses spawn.replace() to
    # avoid mutating the shared SO101_FOLLOWER_CFG used by other tasks.
    robot = SO101_FOLLOWER_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=SO101_FOLLOWER_CFG.spawn.replace(func=_spawn_so101_with_collision_fixes),
        init_state=SO101_FOLLOWER_CFG.init_state.replace(
            pos=(1.88418, 1.27, 0.7362),
            rot=(0.0, 0.0, 0.7071068, 0.7071068),
        ),
    )


@configclass
class ObservationsCfg(SingleArmObservationsCfg):
    """Template policy group only; no per-pillow subtasks.

    The pillows are static prims in scene.usda (with physics injected at
    spawn), not tracked as `RigidObjectCfg` entities, so we cannot expose
    per-pillow grasp signals via `SceneEntityCfg`. Task success is decided
    by the "arm returned to rest pose" termination alone, which is enough
    for teleop-and-record workflows.
    """


@configclass
class TerminationsCfg(SingleArmTerminationsCfg):
    success = DoneTerm(func=mdp.task_done)


@configclass
class PackagePickupEnvCfg(SingleArmTaskEnvCfg):
    """Configuration for the pillow pickup environment."""

    scene: PackagePickupSceneCfg = PackagePickupSceneCfg(env_spacing=8.0)

    observations: ObservationsCfg = ObservationsCfg()

    terminations: TerminationsCfg = TerminationsCfg()

    task_description: str = "Pick up each pillow and place it inside a ServingTray."

    def __post_init__(self) -> None:
        super().__post_init__()
        # Same 240 Hz physics tick as the chess task -- convex-hull colliders
        # around a soft grasp target are noisy at the default 60 Hz.
        self.sim.dt = 1.0 / 240.0
        self.decimation = 4
