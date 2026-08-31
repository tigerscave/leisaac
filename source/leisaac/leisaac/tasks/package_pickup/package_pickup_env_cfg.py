import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, DeformableObjectCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import schemas as sim_schemas
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
from isaaclab.sim.spawners.materials.physics_materials_cfg import (
    SurfaceDeformableBodyMaterialBaseCfg,
)
from isaaclab.sim.utils import bind_physics_material, clone, get_current_stage
from isaaclab.utils import configclass
from leisaac.assets.robots.lerobot import SO101_FOLLOWER_CFG
from leisaac.assets.scenes.kitchen import PACKAGE_PICKUP_CFG
from leisaac.utils.constant import ASSETS_ROOT
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from ..template import (
    SingleArmObservationsCfg,
    SingleArmTaskEnvCfg,
    SingleArmTaskSceneCfg,
    SingleArmTerminationsCfg,
)
from . import mdp


_BAG_USD_PATH = f"{ASSETS_ROOT}/ImageToStl.com_bag.usdz"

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
          but no CollisionAPI, so the deformable bag phases straight through
          the camera housing.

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

# Pose the bag on the table where the user authored it in scene.usda. Move it
# to the opposite side to complete the L<->R task.
_BAG_INIT_POS = (2.070946455001831, 1.044126272201538, 0.9854090936936193)
_BAG_INIT_ROT = (0.70710677, 0.70710677, 0.0, 0.0)


@clone
def _spawn_bag_deformable(prim_path, cfg, translation=None, orientation=None):
    """Spawn the multi-mesh bag USDZ and apply the deformable schema.

    IsaacLab's deformable schema (`define_deformable_body_properties`) hard-fails
    when more than one `Mesh` prim exists under the target path. The ImageToStl
    bag USDZ contains two Mesh prims (mesh0 + mesh1). We suppress the built-in
    deformable pass, deactivate every mesh except the one with the most vertices
    (assumed to be the outer bag surface), then re-run the schema on the single
    remaining active Mesh.
    """
    deformable_props = cfg.deformable_props
    physics_material = cfg.physics_material
    # UsdFileCfg forbids mass_props on deformables; keep it off the base pass.
    mass_props = cfg.mass_props
    cfg.deformable_props = None
    cfg.physics_material = None
    cfg.mass_props = None
    try:
        prim = spawn_from_usd(prim_path, cfg, translation, orientation)
    finally:
        cfg.deformable_props = deformable_props
        cfg.physics_material = physics_material
        cfg.mass_props = mass_props

    stage = get_current_stage()
    top_prim = stage.GetPrimAtPath(prim_path)
    if not top_prim.IsValid():
        return prim

    mesh_prims = [p for p in Usd.PrimRange(top_prim) if p.IsA(UsdGeom.Mesh)]
    if len(mesh_prims) > 1:
        def _vertex_count(p):
            pts = UsdGeom.Mesh(p).GetPointsAttr().Get()
            return len(pts) if pts is not None else 0

        mesh_prims.sort(key=_vertex_count, reverse=True)
        for extra in mesh_prims[1:]:
            extra.SetActive(False)

    if deformable_props is not None:
        deformable_type = (
            "surface" if isinstance(physics_material, SurfaceDeformableBodyMaterialBaseCfg) else "volume"
        )
        sim_schemas.define_deformable_body_properties(prim_path, deformable_props, stage, deformable_type)

    if physics_material is not None:
        material_path = f"{prim_path}/physics_material"
        physics_material.func(material_path, physics_material)
        bind_physics_material(prim_path, material_path, stage=stage)

    return prim


@configclass
class PackagePickupSceneCfg(SingleArmTaskSceneCfg):
    """Scene configuration for the left<->right package pickup task."""

    scene: AssetBaseCfg = PACKAGE_PICKUP_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")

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

    # Deformable bag. Tune `youngs_modulus` (stiffer -> holds shape; softer ->
    # collapses under gripper) after the first teleop test. FEM mesh resolution
    # is no longer configurable in the installed isaaclab_physx build; PhysX
    # picks it automatically. Mass goes on `deformable_props.mass` (not
    # `mass_props`) — the built-in deformable spawner rejects the latter.
    Package = DeformableObjectCfg(
        prim_path="{ENV_REGEX_NS}/Package",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_BAG_USD_PATH,
            func=_spawn_bag_deformable,
            deformable_props=sim_utils.DeformableBodyPropertiesCfg(
                rest_offset=0.0,
                contact_offset=0.00005,
                solver_position_iteration_count=16,
                self_collision=False,
                mass=0.1,
            ),
            physics_material=sim_utils.DeformableBodyMaterialCfg(
                # Soft package around fabric: allow big shape change under the
                # gripper. Low Young's modulus = squishy; low Poisson's ratio
                # lets volume compress (i.e. the bag flattens instead of
                # ballooning). High friction so the gripper doesn't slip.
                youngs_modulus=5e4,
                poissons_ratio=0.15,
                dynamic_friction=0.9,
                elasticity_damping=0.05,
            ),
        ),
        init_state=DeformableObjectCfg.InitialStateCfg(
            pos=_BAG_INIT_POS,
            rot=_BAG_INIT_ROT,
        ),
        debug_vis=False,
    )


@configclass
class ObservationsCfg(SingleArmObservationsCfg):
    """Template policy group + a single package-grasped subtask signal."""

    @configclass
    class SubtaskCfg(ObsGroup):
        pick_package = ObsTerm(func=mdp.package_grasped, params={"object_cfg": SceneEntityCfg("Package")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    subtask_terms: SubtaskCfg = SubtaskCfg()


@configclass
class TerminationsCfg(SingleArmTerminationsCfg):
    success = DoneTerm(func=mdp.task_done)


@configclass
class PackagePickupEnvCfg(SingleArmTaskEnvCfg):
    """Configuration for the package pickup environment."""

    scene: PackagePickupSceneCfg = PackagePickupSceneCfg(env_spacing=8.0)

    observations: ObservationsCfg = ObservationsCfg()

    terminations: TerminationsCfg = TerminationsCfg()

    task_description: str = "Pick up the plastic package and move it from one side of the table to the other."
