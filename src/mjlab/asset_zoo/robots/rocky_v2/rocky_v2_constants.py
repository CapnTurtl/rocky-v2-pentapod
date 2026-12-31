"""Rocky V2 robot configuration: reinforced base, two rigid grippers, three feet.

The MJCF contains 15 locomotion hinges and no embedded actuators. Actuators are
created by mjlab through BuiltinPositionActuatorCfg to avoid duplicate controls.
"""
from math import radians
from pathlib import Path
import mujoco
from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

ROCKY_V2_XML = (
    MJLAB_SRC_PATH / "asset_zoo" / "robots" / "rocky_v2" / "xmls" / "rocky.xml"
)
assert ROCKY_V2_XML.exists(), f"Rocky V2 XML not found: {ROCKY_V2_XML}"

# Ordered limb-by-limb: shoulder, upper-limb/elbow, distal wrist/foot joint.
ROCKY_V2_LEG_JOINTS = (
    "joint_0", "joint_5", "joint_10",   # limb 1: standard foot
    "joint_1", "joint_6", "joint_22",   # limb 2: rigid gripper assembly
    "joint_2", "joint_7", "joint_21",   # limb 3: rigid gripper assembly
    "joint_3", "joint_8", "joint_11",   # limb 4: standard foot
    "joint_4", "joint_9", "joint_12",   # limb 5: standard foot
)

# Provisional simulation parameters. Re-measure real servo response/torque before sim2real.
ROCKY_V2_STIFFNESS = 10.0
ROCKY_V2_DAMPING = 0.3
ROCKY_V2_EFFORT_LIMIT = 1.0

ROCKY_V2_ACTUATOR = BuiltinPositionActuatorCfg(
    target_names_expr=ROCKY_V2_LEG_JOINTS,
    stiffness=ROCKY_V2_STIFFNESS,
    damping=ROCKY_V2_DAMPING,
    effort_limit=ROCKY_V2_EFFORT_LIMIT,
)

# Flat-ground inverse kinematics for the five collision meshes. The gripper
# arms and rigid feet have different joint origins and zero-angle geometry.
ROCKY_V2_BASE_HEIGHT = 0.290
_HOME_DEG = {
    "joint_0": 0.0, "joint_5": -13.293176, "joint_10": 27.326565,
    "joint_1": 0.0, "joint_6": 25.859254, "joint_22": -22.385337,
    "joint_2": 0.0, "joint_7": 27.297442, "joint_21": -23.850135,
    "joint_3": 0.0, "joint_8": 13.293094, "joint_11": -27.318966,
    "joint_4": 0.0, "joint_9": 13.292020, "joint_12": -27.376905,
}

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, ROCKY_V2_BASE_HEIGHT),
    # resolve_expr uses prefix matching. joint_1 must not override joint_11.
    joint_pos={f"^{name}$": radians(_HOME_DEG[name]) for name in ROCKY_V2_LEG_JOINTS},
    joint_vel={".*": 0.0},
)

ROCKY_V2_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(ROCKY_V2_ACTUATOR,),
    soft_joint_pos_limit_factor=0.9,
)

def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ROCKY_V2_XML))
    # The standalone model has its own plane. mjlab supplies the sensed terrain.
    spec.delete(spec.geom("floor"))

    # Resolve mesh paths before MjSpec.attach().
    mesh_dir = (ROCKY_V2_XML.parent / "meshes").resolve()

    for mesh in spec.meshes:
        if mesh.file:
            mesh_path = Path(mesh.file)
            if not mesh_path.is_absolute():
                mesh.file = str((mesh_dir / mesh_path).resolve())

    return spec

def get_rocky_v2_robot_cfg() -> EntityCfg:
    # Keep collision masks/friction authored in the MJCF. In particular, do not
    # apply a blanket CollisionCfg to visual geoms or it may make them collidable.
    return EntityCfg(
        init_state=HOME_KEYFRAME,
        spec_fn=get_spec,
        articulation=ROCKY_V2_ARTICULATION,
    )
