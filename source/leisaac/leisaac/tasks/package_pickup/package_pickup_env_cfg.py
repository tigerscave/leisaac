import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, DeformableObjectCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import schemas as sim_schemas
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
from isaaclab.sim.utils import bind_physics_material, clone, get_current_stage
from isaaclab.utils import configclass
from leisaac.assets.robots.lerobot import SO101_FOLLOWER_CFG
from leisaac.assets.scenes.kitchen import PACKAGE_PICKUP_CFG
from leisaac.utils.constant import ASSETS_ROOT
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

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


# Deformable Pillow_01 uses the authored Pillow_01.usda mesh (same silhouette
# as the rigid Pillow_02 in scene.usda). The raw mesh has ~10.8k vertices,
# which hangs PhysX's volume tetrahedralizer at spawn -- so we lean on
# `DeformableBodyPropertiesCfg.collision_simplification_target_triangle_count`
# to have PhysX simplify the collision mesh before tessellation, and set a
# low `simulation_hexahedral_resolution` to keep the tet count manageable.
#
# We also bake the 0.003 scale into the mesh vertices instead of applying it
# on the Xform: PhysX cooks the tet mesh from the raw mesh points, so leaving
# scale on the Xform would produce tetrahedra 300x too big and physics would
# behave like a giant sluggish pillow. Baking the scale is done by the
# `_spawn_pillow_deformable` hook below.
_PILLOW_01_USD = f"{ASSETS_ROOT}/scenes/chess/Pillow_01.usda"
_PILLOW_01_BAKE_SCALE = 0.003
_PILLOW_01_INIT_POS = (1.8736472600158607, 1.0, 0.85)
_PILLOW_01_INIT_ROT = (1.0, 0.0, 0.0, 0.0)


@clone
def _spawn_pillow_deformable(prim_path, cfg, translation=None, orientation=None):
    """Spawn Pillow_01.usda as a deformable body with a baked-in mesh scale.

    Sequence:
      1. Suppress `deformable_props` / `physics_material` / `mass_props` / cfg
         `scale` on the base `spawn_from_usd` -- we handle those ourselves.
      2. Bake `_PILLOW_01_BAKE_SCALE` into every vertex of the spawned mesh.
         The Xform stays at scale=1, so PhysX cooks tets in meter units.
      3. Apply the deformable body schema (which triggers PhysX's collision
         simplification + hex tessellation using the simplification params
         set on `cfg.deformable_props`).
      4. Spawn + bind the deformable body physics material.
    """
    deformable_props = cfg.deformable_props
    physics_material = cfg.physics_material
    mass_props = cfg.mass_props
    orig_scale = cfg.scale
    cfg.deformable_props = None
    cfg.physics_material = None
    cfg.mass_props = None
    cfg.scale = None
    try:
        prim = spawn_from_usd(prim_path, cfg, translation, orientation)
    finally:
        cfg.deformable_props = deformable_props
        cfg.physics_material = physics_material
        cfg.mass_props = mass_props
        cfg.scale = orig_scale

    stage = get_current_stage()
    top_prim = stage.GetPrimAtPath(prim_path)
    if not top_prim.IsValid():
        return prim

    # Find the single Mesh under the pillow prim and bake the scale into its
    # points. Pillow_01.usda has exactly one Mesh, so no multi-mesh deactivation
    # dance is needed (unlike the old bag USDZ).
    mesh_prim = None
    for descendant in Usd.PrimRange(top_prim):
        if descendant.IsA(UsdGeom.Mesh):
            mesh_prim = descendant
            break
    if mesh_prim is None:
        return prim

    s = _PILLOW_01_BAKE_SCALE
    mesh_geom = UsdGeom.Mesh(mesh_prim)
    points = mesh_geom.GetPointsAttr().Get()
    scaled = Vt.Vec3fArray([Gf.Vec3f(p[0] * s, p[1] * s, p[2] * s) for p in points])
    mesh_geom.GetPointsAttr().Set(scaled)

    if deformable_props is not None:
        sim_schemas.define_deformable_body_properties(prim_path, deformable_props, stage)

    if physics_material is not None:
        material_path = f"{prim_path}/physics_material"
        physics_material.func(material_path, physics_material)
        bind_physics_material(prim_path, material_path, stage=stage)

    return prim


@configclass
class PackagePickupSceneCfg(SingleArmTaskSceneCfg):
    """Scene configuration for the pillow-into-tray pickup task.

    Two pillows with different physics:
      - **Pillow_01** (deformable): spawned via `DeformableObjectCfg` from
        `Pillow_01.usda`. Visibly squishes under the gripper.
      - **Pillow_02** (rigid convex hull): lives in `scene.usda` as pure
        geometry; `_spawn_scene_with_physics` injects RigidBody + collider
        at spawn. Cheaper to simulate but doesn't deform.

    Serving trays live in `scene.usda` too; the same hook adds triangle-mesh
    (concave) colliders so pillows rest inside instead of falling through.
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

    # Volume deformable Pillow_01 -- same pillow silhouette as the rigid
    # Pillow_02 in scene.usda. The custom `_spawn_pillow_deformable` bakes the
    # 0.003 mesh scale into vertex points, then applies the deformable schema.
    #
    # The two `collision_simplification_*` params + a low
    # `simulation_hexahedral_resolution` are what let PhysX handle the 10.7k
    # source vertices: it simplifies the collision mesh to ~400 tris, then
    # tessellates into ~5^3 hex cells (~125 tets) for simulation. Bump these
    # numbers up if the pillow looks too blobby; drop them if it hangs again.
    Pillow_01: DeformableObjectCfg = DeformableObjectCfg(
        prim_path="{ENV_REGEX_NS}/Pillow_01",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_PILLOW_01_USD,
            func=_spawn_pillow_deformable,
            deformable_props=sim_utils.DeformableBodyPropertiesCfg(
                rest_offset=0.0,
                contact_offset=0.0005,
                solver_position_iteration_count=16,
                self_collision=False,
                simulation_hexahedral_resolution=5,
                collision_simplification=True,
                collision_simplification_remeshing=True,
                collision_simplification_target_triangle_count=400,
            ),
            physics_material=sim_utils.DeformableBodyMaterialCfg(
                # Soft-pillow tuning: low Young's modulus so the pillow squishes
                # under the gripper; moderate Poisson's ratio so volume is mostly
                # preserved; high friction so the gripper doesn't slip.
                # `density` is how mass gets set on a deformable (there's no
                # mass field on DeformableBodyPropertiesCfg in this API);
                # 300 kg/m^3 gives roughly 100-200 g for pillow-sized volumes.
                density=300.0,
                youngs_modulus=5e4,
                poissons_ratio=0.3,
                dynamic_friction=0.9,
                elasticity_damping=0.05,
            ),
        ),
        init_state=DeformableObjectCfg.InitialStateCfg(
            pos=_PILLOW_01_INIT_POS,
            rot=_PILLOW_01_INIT_ROT,
        ),
        debug_vis=False,
    )


@configclass
class ObservationsCfg(SingleArmObservationsCfg):
    """Template policy group + a subtask signal for the deformable pillow.

    Only the deformable Pillow_01 exposes a grasp observation -- Pillow_02
    lives inside scene.usda (not tracked as a separate SceneEntityCfg
    entity), so we can't wire an ObsTerm to it. Grasp success on the rigid
    pillow can be added later by promoting it to a RigidObjectCfg.
    """

    @configclass
    class SubtaskCfg(ObsGroup):
        pick_pillow_01 = ObsTerm(
            func=mdp.deformable_pillow_grasped, params={"object_cfg": SceneEntityCfg("Pillow_01")}
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    subtask_terms: SubtaskCfg = SubtaskCfg()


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
