"""Rocky pentapod velocity-tracking environment configuration."""

from dataclasses import replace
import copy
import mujoco
import torch

from mjlab.asset_zoo.robots.rocky_v2.rocky_v2_constants import (
    ROCKY_V2_BASE_HEIGHT,
    ROCKY_V2_LEG_JOINTS,
    get_rocky_v2_robot_cfg,
)
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import events as event_fns
from mjlab.managers import (
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.managers.event_manager import EventTermCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.sim import MujocoCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

FOOT_CONTACT_BODY_NAMES = (
    "Claw1", "Claw2_1", "Claw2_2", "Claw2_3",
    "Claw3_1", "Claw3_2", "Claw3_3", "Claw4", "Claw5",
)
FOOT_BODY_EXPR = r"^(Claw1|Claw2_[123]|Claw3_[123]|Claw4|Claw5)$"
FOOT_GEOM_EXPR = r"^(Claw1|Claw2_[123]|Claw3_[123]|Claw4|Claw5)_col$"
WORM_BODY_EXPR = r"^(Worm2|Worm3)$"
INTERLIMB_BODY_EXPR = r"^(Shoulder[1-5]|Limb[1-5]|Wrist[23]|Worm[23])$"
FOOT_BODY_NAMES = ("Claw1", "Gripper2", "Gripper3", "Claw4", "Claw5")
FOOT_BODY_GROUPS = ((0,), (1, 2, 3), (4, 5, 6), (7,), (8,))
PROXIMAL_LIFT_JOINT_NAMES = tuple(f"joint_{index}" for index in range(5, 10))
# The distal pivot of each upper limb is the anatomical elbow/knee anchor.
# For the two gripper limbs this is the wrist body at the joint before the worm.
KNEE_ANCHOR_BODY_NAMES = ("Claw1", "Wrist2", "Wrist3", "Claw4", "Claw5")
DISTAL_FOLD_JOINT_NAMES = (
    "joint_10", "joint_22", "joint_21", "joint_11", "joint_12"
)
# At the home pose, positive rotation raises limbs 1–3; negative raises 4–5.
PROXIMAL_LIFT_UPWARD_SIGNS = (1.0, 1.0, 1.0, -1.0, -1.0)
FOOT_TIP_TOLERANCE = 0.04
FOOT_TIP_SITE_SUFFIX = "_tip"


def _group_foot_values(values: torch.Tensor, reduction: str) -> torch.Tensor:
    """Reduce distal claw sensors into the five physical end-effectors."""
    grouped = []
    for indices in FOOT_BODY_GROUPS:
        selected = values[..., list(indices)]
        if len(indices) == 1:
            value = selected[..., 0]
        elif reduction == "any":
            value = selected.bool().any(dim=-1)
        elif reduction == "min":
            value = selected.amin(dim=-1)
        elif reduction == "max":
            value = selected.amax(dim=-1)
        else:
            raise ValueError(f"Unsupported foot sensor reduction: {reduction}")
        grouped.append(value)
    return torch.stack(grouped, dim=-1)
TARGET_BASE_TILT_RAD = 0.2617993877991494  # soft 15-degree reference
RECOVERY_TILT_LIMIT_RAD = 0.4363323129985824  # 25-degree fall recovery cutoff


# ------------------------------------------------------------------
# REWARD & TERMINATION FUNCTIONS
# ------------------------------------------------------------------

def reward_track_lin_vel_xy(env, command_name: str = "twist", std: float = 0.25):
    """Exponential tracking penalty for XY linear velocity commands."""
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - envs_mdp.base_lin_vel(env)[:, :2]),
        dim=1,
    )
    return torch.exp(-lin_vel_error / (std**2))


def reward_forward_progress(
    env,
    command_name: str = "twist",
    command_threshold: float = 0.05,
    max_speed: float = 0.3,
):
    """Reward measurable world-forward travel while a forward command is active."""
    command = env.command_manager.get_command(command_name)
    forward_speed = env.scene["robot"].data.root_link_lin_vel_w[:, 0]
    commanded_forward = (command[:, 0] > command_threshold).float()
    progress_fraction = torch.clamp(
        forward_speed / max_speed, min=0.0, max=1.0
    )
    env.extras["log"]["Metrics/forward_speed_m_s"] = forward_speed.mean()
    env.extras["log"]["Metrics/forward_progress_fraction"] = (
        progress_fraction * commanded_forward
    ).mean()
    env.extras["log"]["Metrics/commanded_forward_fraction"] = (
        commanded_forward.mean()
    )
    return progress_fraction * commanded_forward


def reward_track_ang_vel_z(env, command_name: str = "twist", std: float = 0.5):
    """Exponential tracking penalty for Z angular velocity commands."""
    ang_vel_error = torch.square(
        env.command_manager.get_command(command_name)[:, 2] - envs_mdp.base_ang_vel(env)[:, 2]
    )
    return torch.exp(-ang_vel_error / (std**2))


def reward_base_height(
    env, target_height: float = ROCKY_V2_BASE_HEIGHT, tolerance: float = 0.05
):
    """Penalize base height error relative to a 5 cm tolerance."""
    base_z = env.scene["robot"].data.root_link_pos_w[:, 2]
    return -torch.square((base_z - target_height) / tolerance)


def reward_ang_vel_xy_l2(env):
    """Penalize angular velocity around X (roll) and Y (pitch) axes."""
    return torch.sum(torch.square(envs_mdp.base_ang_vel(env)[:, :2]), dim=1)


def terminate_low_base(env, min_height: float = 0.05):
    """Terminate environment when base falls below minimum threshold."""
    base_z = env.scene["robot"].data.root_link_pos_w[:, 2]
    return base_z < min_height


def terminate_body_contact(env, force_threshold: float = 15.0):
    """Terminate if the robot's body makes significant ground contact."""
    contact_sensor = env.scene.sensors.get("body_ground_contact")
    if contact_sensor is None or not hasattr(contact_sensor.data, "force"):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    forces = contact_sensor.data.force
    force_magnitude = torch.sum(torch.norm(forces, dim=-1), dim=-1)
    return force_magnitude > force_threshold


def terminate_worm_ground_contact(env):
    """Stop an episode if either protected worm gear touches terrain."""
    sensor = env.scene.sensors.get("worm_gear_ground_contact")
    if sensor is None or sensor.data.found is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return (sensor.data.found > 0).any(dim=-1)


def reward_upright_posture(env):
    """Bonus for keeping the projected gravity vector aligned with the Z axis."""
    proj_grav = envs_mdp.projected_gravity(env)
    return -proj_grav[:, 2]


def reward_tilt_excess(env, target_tilt: float = TARGET_BASE_TILT_RAD):
    """Softly discourage sustained tilt beyond a relaxed reference angle."""
    proj_grav = envs_mdp.projected_gravity(env)
    tilt = torch.acos(torch.clamp(-proj_grav[:, 2], -1.0, 1.0))
    tilt_degrees = tilt * (180.0 / 3.141592653589793)
    env.extras["log"]["Metrics/base_tilt_deg_mean"] = tilt_degrees.mean()
    env.extras["log"]["Metrics/base_tilt_deg_max"] = tilt_degrees.max()
    env.extras["log"]["Metrics/base_tilt_over_target_fraction"] = (
        (tilt > target_tilt).float().mean()
    )
    env.extras["log"]["Metrics/base_tilt_target_deg"] = target_tilt * (180.0 / 3.141592653589793)
    excess_tilt = torch.clamp(tilt - target_tilt, min=0.0)
    return torch.square(excess_tilt / target_tilt)


def reward_undesired_contacts(env):
    """Penalize ground contact forces on the robot base/body."""
    contact_sensor = env.scene.sensors.get("body_ground_contact")
    if contact_sensor is None or not hasattr(contact_sensor.data, "force"):
        return torch.zeros(env.num_envs, device=env.device)

    forces = contact_sensor.data.force
    force_magnitude = torch.sum(torch.norm(forces, dim=-1), dim=-1)
    return torch.clamp(force_magnitude, max=10.0) / 10.0


def reward_interlimb_contact(env):
    """Penalize contacts on non-foot structural links."""
    sensor = env.scene.sensors.get("interlimb_contact")
    if sensor is None or sensor.data.found is None:
        return torch.zeros(env.num_envs, device=env.device)

    contact = (sensor.data.found > 0).any(dim=-1)
    env.extras["log"]["Metrics/interlimb_contact_fraction"] = contact.float().mean()
    return contact.float()


def reward_knee_outward_pose(
    env,
    target_radius_per_leg: tuple[float, float, float, float, float] = (
        0.220, 0.160, 0.170, 0.240, 0.240
    ),
    radial_tolerance: float = 0.025,
    tangential_tolerance: float = 0.020,
    tangential_weight: float = 1.5,
):
    """Penalize knee anchors tucked inside or far off each leg's outward ray.

    The distal pivot positions are measured relative to Base_Link in its local
    frame. Each leg's ray follows its neutral knee bearing. The shoulder mounts
    are offset, so using their bearings penalized even the level stance. The
    Knee errors are summed across all five legs, with extra weight on the
    worst knee so a single inward fold cannot disappear in the average. The
    Per-leg radial thresholds respect each linkage's reachable range. They
    measure knee-center projection from the base origin, not mesh clearance.
    """
    robot = env.scene["robot"]
    body_ids = getattr(env, "_rocky_v2_knee_outward_body_ids", None)
    if body_ids is None:
        name_to_id = {name: i for i, name in enumerate(robot.body_names)}
        required = ("Base_Link", *KNEE_ANCHOR_BODY_NAMES)
        missing = [name for name in required if name not in name_to_id]
        if missing:
            raise RuntimeError(f"Missing Rocky knee-pose bodies: {missing}")
        # Evaluate the default pose once, independently of the first action.
        model = env.sim.mj_model
        home = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, home, model.key("init_state").id)
        mujoco.mj_kinematics(model, home)
        base = home.body("robot/Base_Link")
        bearings = []
        for name in KNEE_ANCHOR_BODY_NAMES:
            delta = home.body(f"robot/{name}").xpos - base.xpos
            bearings.append((delta @ base.xmat.reshape(3, 3))[:2].tolist())
        rays = torch.tensor(
            bearings, device=env.device, dtype=robot.data.joint_pos.dtype
        )
        body_ids = (
            name_to_id["Base_Link"],
            tuple(name_to_id[name] for name in KNEE_ANCHOR_BODY_NAMES),
            torch.nn.functional.normalize(rays, dim=-1).unsqueeze(0),
        )
        env._rocky_v2_knee_outward_body_ids = body_ids

    base_id, knee_ids, outward = body_ids
    positions_w = robot.data.body_link_pos_w
    base_pos_w = positions_w[:, base_id, :]
    knees_rel_w = positions_w[:, knee_ids, :] - base_pos_w.unsqueeze(1)
    base_quat_w = robot.data.root_link_quat_w.unsqueeze(1).expand(-1, 5, -1)
    knees_b = quat_apply_inverse(base_quat_w, knees_rel_w)

    knee_xy = knees_b[..., :2]
    radial_projection = torch.sum(knee_xy * outward, dim=-1)
    tangent_offset = knee_xy - radial_projection.unsqueeze(-1) * outward
    tangential_distance = torch.linalg.vector_norm(tangent_offset, dim=-1)

    target_radii = torch.as_tensor(
        target_radius_per_leg,
        device=radial_projection.device,
        dtype=radial_projection.dtype,
    ).unsqueeze(0)
    inward_error = torch.clamp(target_radii - radial_projection, min=0.0)
    sideways_error = torch.clamp(
        tangential_distance - tangential_tolerance, min=0.0
    )
    radial_scaled = inward_error / radial_tolerance
    tangential_scaled = sideways_error / tangential_tolerance
    radial_cost = torch.where(
        radial_scaled <= 1.0,
        0.5 * radial_scaled.square(),
        radial_scaled - 0.5,
    )
    tangential_cost = torch.where(
        tangential_scaled <= 1.0,
        0.5 * tangential_scaled.square(),
        tangential_scaled - 0.5,
    )
    per_knee_cost = radial_cost + tangential_weight * tangential_cost

    env.extras["log"]["Metrics/knee_radial_projection_mean_m"] = (
        radial_projection.mean()
    )
    env.extras["log"]["Metrics/knee_radial_projection_min_m"] = (
        radial_projection.min(dim=-1).values.mean()
    )
    env.extras["log"]["Metrics/knee_inside_target_fraction"] = (
        (radial_projection < target_radii).float().mean()
    )
    env.extras["log"]["Metrics/knee_tangential_offset_mean_m"] = (
        tangential_distance.mean()
    )
    for leg_index in range(5):
        leg_name = f"Limb{leg_index + 1}"
        env.extras["log"][f"Metrics/knee_{leg_name}_radial_m"] = (
            radial_projection[:, leg_index].mean()
        )
        env.extras["log"][f"Metrics/knee_{leg_name}_target_m"] = (
            target_radii[0, leg_index]
        )
        env.extras["log"][f"Metrics/knee_{leg_name}_tangential_m"] = (
            tangential_distance[:, leg_index].mean()
        )
        env.extras["log"][f"Metrics/knee_{leg_name}_cost"] = (
            per_knee_cost[:, leg_index].mean()
        )
    return per_knee_cost.sum(dim=-1) + 0.5 * per_knee_cost.max(dim=-1).values


def reward_distal_joint_fold(env, fold_start: float = 0.55):
    """Discourage the foot/wrist joint folding back under the chassis.

    Measure corrections from each foot's own vertical stance angle.
    """
    robot = env.scene["robot"]
    joint_ids = getattr(env, "_rocky_v2_distal_fold_joint_ids", None)
    if joint_ids is None:
        joint_ids, matched_names = robot.find_joints(
            DISTAL_FOLD_JOINT_NAMES, preserve_order=True
        )
        if tuple(matched_names) != DISTAL_FOLD_JOINT_NAMES:
            raise RuntimeError(
                "Rocky V2 distal joints did not resolve in limb order: "
                f"{matched_names}"
            )
        env._rocky_v2_distal_fold_joint_ids = joint_ids

    angles = torch.abs(
        robot.data.joint_pos[:, joint_ids] - robot.data.default_joint_pos[:, joint_ids]
    )
    max_angle = 1.5707963267948966
    normalized_fold = torch.clamp(
        (angles - fold_start) / (max_angle - fold_start), min=0.0, max=1.0
    )
    per_foot_cost = normalized_fold.square()
    env.extras["log"]["Metrics/distal_joint_fold_cost"] = per_foot_cost.mean()
    for foot_index, foot_name in enumerate(FOOT_BODY_NAMES):
        env.extras["log"][f"Metrics/distal_joint_angle_{foot_name}"] = (
            angles[:, foot_index].mean()
        )
        env.extras["log"][f"Metrics/distal_joint_fold_{foot_name}"] = (
            per_foot_cost[:, foot_index].mean()
        )
    return per_foot_cost.mean(dim=-1) + 0.5 * per_foot_cost.max(dim=-1).values


def reward_worm_ground_contact(env):
    """Penalize any contact between a protected worm gear and terrain."""
    sensor = env.scene.sensors.get("worm_gear_ground_contact")
    if sensor is None or sensor.data.found is None:
        return torch.zeros(env.num_envs, device=env.device)
    contact = (sensor.data.found > 0).any(dim=-1)
    env.extras["log"]["Metrics/worm_gear_ground_contact_fraction"] = contact.float().mean()
    return contact.float()


def _foot_tip_contact_signals(env):
    """Return per-claw contact, tip-valid contact, and a soft tip score."""
    sensor = env.scene.sensors.get("feet_ground_contact")
    if sensor is None or sensor.data.found is None or sensor.data.pos is None:
        raise RuntimeError("Rocky V2 requires claw contact positions for tip walking")

    robot = env.scene["robot"]
    site_ids = getattr(env, "_rocky_v2_foot_tip_site_ids", None)
    if site_ids is None:
        site_names = tuple(
            name.removesuffix("_col") + FOOT_TIP_SITE_SUFFIX
            for name in sensor.primary_names
        )
        site_ids, resolved_names = robot.find_sites(site_names, preserve_order=True)
        if tuple(resolved_names) != site_names:
            raise RuntimeError(
                f"Rocky V2 foot contact geoms do not align with tip sites: {site_names}"
            )
        env._rocky_v2_foot_tip_site_ids = tuple(site_ids)

    tip_positions = robot.data.site_pos_w[:, site_ids, :]
    distances = torch.linalg.vector_norm(sensor.data.pos - tip_positions, dim=-1)
    contact = sensor.data.found > 0
    tip_contact = contact & (distances <= FOOT_TIP_TOLERANCE)
    tip_score = torch.clamp(1.0 - distances / FOOT_TIP_TOLERANCE, min=0.0) * contact.float()

    contact_count = contact.float().sum().clamp(min=1.0)
    env.extras["log"]["Metrics/foot_tip_contact_fraction"] = (
        tip_contact.float().sum() / contact_count
    )
    return contact, tip_contact, tip_score


def reward_foot_contact(env):
    """Reward contacts close to the claw's actual distal tip."""
    _, _, tip_score = _foot_tip_contact_signals(env)
    return _group_foot_values(tip_score, "max").mean(dim=-1)


def reward_foot_side_contact(env):
    """Discourage landing on the side of a claw instead of its distal tip."""
    contact, tip_contact, _ = _foot_tip_contact_signals(env)
    side_contact = contact & ~tip_contact
    env.extras["log"]["Metrics/foot_side_contact_fraction"] = side_contact.float().mean()
    return side_contact.float().sum(dim=-1) / len(FOOT_CONTACT_BODY_NAMES)


def reward_foot_support(env, min_support: int = 3):
    """Reward a stable support set across the five feet and grippers."""
    _, tip_contact, _ = _foot_tip_contact_signals(env)
    in_contact = _group_foot_values(tip_contact, "any")
    support_count = torch.sum(in_contact, dim=-1)
    env.extras["log"]["Metrics/feet_in_contact_mean"] = support_count.float().mean()
    support_deficit = torch.clamp(
        min_support - support_count.float(), min=0.0
    )
    return -0.75 * support_deficit


def reward_foot_cycle_balance(
    env,
    min_swing_fraction: float = 0.18,
    max_swing_fraction: float = 0.32,
    history_decay: float = 0.98,
    penalty_scale: float = 4.0,
):
    """Enforce a recent, per-foot swing share across episode resets."""
    _, tip_contact, _ = _foot_tip_contact_signals(env)
    in_contact = _group_foot_values(tip_contact, "any")
    swing = (~in_contact).float()
    history = getattr(env, "_rocky_v2_foot_swing_ema", None)
    if history is None or history.shape != swing.shape:
        history = torch.zeros_like(swing)
    history = history_decay * history + (1.0 - history_decay) * swing
    env._rocky_v2_foot_swing_ema = history

    underuse = torch.clamp(min_swing_fraction - history, min=0.0)
    overuse = torch.clamp(history - max_swing_fraction, min=0.0)
    per_foot_cost = penalty_scale * (underuse + overuse)
    env.extras["log"]["Metrics/foot_cycle_balance_cost"] = (
        per_foot_cost.sum(dim=-1).mean()
    )
    env.extras["log"]["Metrics/foot_swing_min"] = history.min(dim=-1).values.mean()
    for foot_index, foot_name in enumerate(FOOT_BODY_NAMES):
        env.extras["log"][f"Metrics/foot_swing_ema_{foot_name}"] = (
            history[:, foot_index].mean()
        )
        env.extras["log"][f"Metrics/foot_contact_ema_{foot_name}"] = (
            1.0 - history[:, foot_index]
        ).mean()
        env.extras["log"][f"Metrics/foot_cycle_penalty_{foot_name}"] = (
            per_foot_cost[:, foot_index].mean()
        )
    return per_foot_cost.sum(dim=-1)


def reward_simultaneous_swing(env, max_swing_feet: int = 2):
    """Prefer a slow wave crawl with no more than two feet lifted together."""
    _, tip_contact, _ = _foot_tip_contact_signals(env)
    in_contact = _group_foot_values(tip_contact, "any")
    swing_count = (~in_contact).sum(dim=-1).float()
    excess = torch.clamp(swing_count - max_swing_feet, min=0.0)
    env.extras["log"]["Metrics/simultaneous_swing_mean"] = swing_count.mean()
    env.extras["log"]["Metrics/over_two_swing_fraction"] = (
        (swing_count > max_swing_feet).float().mean()
    )
    return torch.square(excess / max(1, 5 - max_swing_feet))
def reward_foot_lift(
    env,
    min_air_time: float = 0.05,
    max_air_time: float = 0.6,
    min_clearance: float = 0.05,
    target_clearance: float = 0.06,
    min_support: int = 3,
    command_name: str = "twist",
    command_threshold: float = 0.02,
    target_lift_angle: float = 0.55,
    lift_joint_bonus: float = 2.0,
    min_lift_share: float = 0.18,
    lift_balance_penalty_scale: float = 0.75,
    wrong_direction_penalty_scale: float = 0.5,
    stance_prelift_bonus_scale: float = 1.5,
    stance_wrong_direction_penalty_scale: float = 1.0,
):
    """Reward foot clearance and upward proximal-joint motion during supported swings."""
    contact_sensor = env.scene.sensors.get("feet_ground_contact")
    height_sensor = env.scene.sensors.get("foot_height_scan")
    if contact_sensor is None or height_sensor is None:
        raise RuntimeError("Rocky V2 requires foot contact and height sensors")

    robot = env.scene["robot"]
    data = contact_sensor.data
    if data.found is None or data.current_air_time is None or data.last_air_time is None:
        raise RuntimeError("Foot contact sensor must report found and air-time fields")

    raw_in_contact = data.found > 0
    raw_foot_heights = height_sensor.data.heights
    if raw_foot_heights.shape != raw_in_contact.shape:
        raise ValueError(
            "foot_height_scan frames must align with distal claw bodies: "
            f"got heights {tuple(raw_foot_heights.shape)} and contacts "
            f"{tuple(raw_in_contact.shape)}"
        )
    _, tip_contact, _ = _foot_tip_contact_signals(env)
    in_contact = _group_foot_values(tip_contact, "any")
    foot_heights = _group_foot_values(raw_foot_heights, "min")
    current_air_time = _group_foot_values(data.current_air_time, "min")
    last_air_time = _group_foot_values(data.last_air_time, "max")
    first_contact = _group_foot_values(
        contact_sensor.compute_first_contact(dt=env.step_dt), "any"
    )

    # Calibrate each body-frame height from its own stance samples. This makes
    # clearance relative to that foot's contact pose, independent of mesh offsets.
    stance_heights = getattr(env, "_rocky_v2_foot_stance_heights", None)
    if stance_heights is None or stance_heights.shape != foot_heights.shape:
        stance_heights = foot_heights.detach().clone()
    else:
        stance_heights = torch.where(
            in_contact,
            0.99 * stance_heights + 0.01 * foot_heights.detach(),
            stance_heights,
        )
    env._rocky_v2_foot_stance_heights = stance_heights
    relative_clearance = torch.clamp(foot_heights - stance_heights, min=0.0)

    support_count = torch.sum(in_contact, dim=-1)
    support_ok = support_count >= min_support
    lift_support_ok = support_count >= min_support
    # Continue rewarding visible clearance through slower swings; use the
    # duration limit only as a gentle prompt to land and begin the next step.
    valid_swing = (~in_contact) & (current_air_time >= min_air_time)
    # Give every swing a useful gradient from the ground up to the target,
    # then add a small deficit cost below the requested minimum clearance.
    clearance_score = torch.clamp(
        relative_clearance / target_clearance,
        min=0.0,
        max=1.0,
    )
    # Reward clearances mainly during the early part of a swing. This avoids
    # teaching a leg to stay raised after it has stopped making forward progress.
    swing_freshness = torch.clamp(
        1.0 - current_air_time / max_air_time, min=0.0, max=1.0
    )
    lift_reward = torch.clamp(
        torch.sum(
            clearance_score * valid_swing.float() * swing_freshness,
            dim=-1,
        ),
        max=2.0,
    )

    command = env.command_manager.get_command(command_name)
    if command is not None:
        command_magnitude = (
            torch.linalg.vector_norm(command[:, :2], dim=-1)
            + torch.abs(command[:, 2])
        )
        moving = command_magnitude > command_threshold
    else:
        moving = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    balance_history = getattr(env, "_rocky_v2_foot_lift_ema", None)
    if balance_history is None or balance_history.shape != foot_heights.shape:
        balance_history = torch.zeros_like(foot_heights)

    supported_swing_mask = (
        valid_swing.float()
        * lift_support_ok.unsqueeze(-1).float()
        * moving.unsqueeze(-1).float()
    )
    lift_joint_ids = getattr(env, "_rocky_v2_proximal_lift_joint_ids", None)
    if lift_joint_ids is None:
        lift_joint_ids, matched_names = robot.find_joints(
            PROXIMAL_LIFT_JOINT_NAMES, preserve_order=True
        )
        if tuple(matched_names) != PROXIMAL_LIFT_JOINT_NAMES:
            raise RuntimeError(
                "Rocky V2 proximal lift joints did not resolve in limb order: "
                f"{matched_names}"
            )
        env._rocky_v2_proximal_lift_joint_ids = lift_joint_ids
    # Measure lift from the same neutral pose used by the actor and actuators.
    lift_joint_positions = (
        robot.data.joint_pos[:, lift_joint_ids]
        - robot.data.default_joint_pos[:, lift_joint_ids]
    )
    upward_signs = torch.as_tensor(
        PROXIMAL_LIFT_UPWARD_SIGNS,
        device=lift_joint_positions.device,
        dtype=lift_joint_positions.dtype,
    ).unsqueeze(0)
    signed_lift_angles = lift_joint_positions * upward_signs
    lift_joint_scores = torch.clamp(
        signed_lift_angles / target_lift_angle, min=0.0, max=1.0
    )
    wrong_direction_scores = torch.clamp(
        -signed_lift_angles / target_lift_angle, min=0.0, max=1.0
    )
    supported_lift_joint_score = (
        (lift_joint_scores * supported_swing_mask).sum(dim=-1)
        / supported_swing_mask.sum(dim=-1).clamp_min(1.0)
    )
    supported_wrong_direction_score = (
        (wrong_direction_scores * supported_swing_mask).sum(dim=-1)
        / supported_swing_mask.sum(dim=-1).clamp_min(1.0)
    )
    supported_foot_lift = clearance_score * supported_swing_mask
    clearance_deficit = torch.clamp(
        (min_clearance - relative_clearance) / min_clearance,
        min=0.0,
        max=1.0,
    )
    low_clearance_penalty = (
        clearance_deficit.square() * supported_swing_mask * swing_freshness
    ).sum(dim=-1)
    # A one-second horizon responds quickly when one leg is underused.
    balance_decay = 0.98
    balance_history = (
        balance_decay * balance_history
        + (1.0 - balance_decay) * supported_foot_lift
    )
    env._rocky_v2_foot_lift_ema = balance_history
    balance_score = balance_history.min(dim=-1).values
    balance_deficit = torch.clamp(1.0 - balance_history, min=0.0, max=1.0)
    per_foot_balance_bonus = (supported_foot_lift * balance_deficit).sum(dim=-1)
    lift_share_deficit = (
        torch.clamp(min_lift_share - balance_history, min=0.0)
        / max(min_lift_share, 1.0e-6)
    )
    lift_share_penalty = (
        lift_share_deficit.mean(dim=-1)
        * lift_support_ok.float()
        * moving.float()
    )
    # A foot that never enters swing gets no swing-only lift gradient. Give
    # underused feet a stance-phase pre-lift cue on their proximal shoulder
    # joint, so the policy can learn to unload and begin a real swing.
    stance_prelift_mask = (
        in_contact.float()
        * lift_support_ok.unsqueeze(-1).float()
        * moving.unsqueeze(-1).float()
    )
    underused_stance_lift_bonus = (
        lift_joint_scores * lift_share_deficit * stance_prelift_mask
    ).sum(dim=-1)
    underused_stance_wrong_direction = (
        wrong_direction_scores.square()
        * lift_share_deficit
        * stance_prelift_mask
    ).sum(dim=-1)
    supported_lift = (
        lift_reward + 4.0 * per_foot_balance_bonus + 0.75 * balance_score
    ) * lift_support_ok.float() * moving.float()
    valid_landings = (
        first_contact
        & in_contact
        & (last_air_time >= min_air_time)
        & (last_air_time <= max_air_time)
    )
    other_support_count = support_count - torch.sum(valid_landings, dim=-1)
    supported_landing_per_foot = (
        valid_landings
        & (other_support_count.unsqueeze(-1) >= max(2, min_support - 1))
        & moving.unsqueeze(-1)
    )
    supported_landing_count = supported_landing_per_foot.sum(dim=-1).float()
    overlong_swing = (current_air_time > max_air_time) & (~in_contact)
    overlong_swing_count = overlong_swing.sum(dim=-1).float()
    excess_clearance = torch.clamp(relative_clearance - target_clearance, min=0.0)
    high_clearance_penalty = (
        (excess_clearance / target_clearance).square() * valid_swing.float()
    ).sum(dim=-1)

    lifted_swing = valid_swing & (relative_clearance >= min_clearance)
    env.extras["log"]["Metrics/foot_clearance_mean"] = relative_clearance.mean()
    env.extras["log"]["Metrics/proximal_lift_joint_score"] = (
        supported_lift_joint_score.mean()
    )
    env.extras["log"]["Metrics/proximal_wrong_direction_score"] = (
        supported_wrong_direction_score.mean()
    )
    supported_swing_count = supported_swing_mask.sum().clamp_min(1.0)
    env.extras["log"]["Metrics/foot_under_min_fraction"] = (
        ((relative_clearance < min_clearance).float() * supported_swing_mask).sum()
        / supported_swing_count
    )
    env.extras["log"]["Metrics/max_foot_clearance"] = relative_clearance.max()
    env.extras["log"]["Metrics/foot_lift_balance_min"] = balance_score.mean()
    env.extras["log"]["Metrics/underused_stance_prelift_bonus"] = (
        underused_stance_lift_bonus.mean()
    )
    env.extras["log"]["Metrics/underused_stance_wrong_direction"] = (
        underused_stance_wrong_direction.mean()
    )
    env.extras["log"]["Metrics/overlong_swing_count"] = overlong_swing_count.mean()
    env.extras["log"]["Metrics/support_ok_fraction"] = support_ok.float().mean()
    env.extras["log"]["Metrics/supported_swing_fraction"] = (
        (valid_swing.any(dim=-1) & lift_support_ok & moving).float().mean()
    )
    env.extras["log"]["Metrics/supported_lift_fraction"] = (
        (lifted_swing.any(dim=-1) & lift_support_ok & moving).float().mean()
    )
    for foot_index, foot_name in enumerate(FOOT_BODY_NAMES):
        swing_mask = valid_swing[:, foot_index].float()
        swing_count = swing_mask.sum().clamp(min=1.0)
        env.extras["log"][f"Metrics/foot_clearance_{foot_name}"] = (
            relative_clearance[:, foot_index] * swing_mask
        ).sum() / swing_count
        env.extras["log"][f"Metrics/foot_lift_ema_{foot_name}"] = (
            balance_history[:, foot_index].mean()
        )
        env.extras["log"][f"Metrics/foot_lift_share_deficit_{foot_name}"] = (
            lift_share_deficit[:, foot_index].mean()
        )
        env.extras["log"][f"Metrics/foot_swing_fraction_{foot_name}"] = (
            swing_mask.mean()
        )
        env.extras["log"][f"Metrics/proximal_lift_angle_{foot_name}"] = (
            signed_lift_angles[:, foot_index] * supported_swing_mask[:, foot_index]
        ).sum() / supported_swing_mask[:, foot_index].sum().clamp_min(1.0)
    return (
        supported_lift
        + lift_joint_bonus * supported_lift_joint_score
        + 0.75 * supported_landing_count
        - lift_balance_penalty_scale * lift_share_penalty
        - wrong_direction_penalty_scale * supported_wrong_direction_score
        + stance_prelift_bonus_scale * underused_stance_lift_bonus
        - stance_wrong_direction_penalty_scale * underused_stance_wrong_direction
        - 1.50 * overlong_swing_count
        - 0.50 * low_clearance_penalty
        - 0.75 * high_clearance_penalty
    )


def _configure_rocky_floor(spec):
    """Use the standalone floor's collision bits on the sensed scene plane."""
    terrain = spec.geom("terrain")
    terrain.contype = 128
    terrain.conaffinity = 95  # All five leg bits and Base_Link.
    terrain.friction[:] = (1.0, 0.005, 0.0001)


def rocky_v2_velocity_env_cfg(play: bool = False):
    """Create the Rocky pentapod velocity-tracking environment."""
    cfg = make_velocity_env_cfg()

    # ------------------------------------------------------------------
    # ROBOT & SENSORS
    # ------------------------------------------------------------------

    cfg.scene.entities = {
        "robot": get_rocky_v2_robot_cfg(),
    }

    foot_height_cfg = TerrainHeightSensorCfg(
        name="foot_height_scan",
        frame=tuple(
            ObjRef(type="site", name=f"{name}_tip", entity="robot")
            for name in FOOT_CONTACT_BODY_NAMES
        ),
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=4),
        ray_alignment="world",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=False,
    )

    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="geom", pattern=FOOT_GEOM_EXPR, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force", "pos"),
        reduce="maxforce",
        track_air_time=True,
        num_slots=1,
    )

    body_ground_cfg = ContactSensorCfg(
        name="body_ground_contact",
        primary=ContactMatch(
            mode="body",
            pattern=r"^(?!Claw1$|Claw2_[123]$|Claw3_[123]$|Claw4$|Claw5$).+",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )

    worm_gear_ground_cfg = ContactSensorCfg(
        name="worm_gear_ground_contact",
        primary=ContactMatch(mode="body", pattern=WORM_BODY_EXPR, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )

    interlimb_contact_cfg = ContactSensorCfg(
        name="interlimb_contact",
        primary=ContactMatch(
            mode="body", pattern=INTERLIMB_BODY_EXPR, entity="robot"
        ),
        fields=("found",),
        reduce="maxforce",
        num_slots=1,
    )

    cfg.scene.sensors = (
        foot_height_cfg,
        feet_ground_cfg,
        body_ground_cfg,
        worm_gear_ground_cfg,
        interlimb_contact_cfg,
    )

    # ------------------------------------------------------------------
    # OBSERVATIONS
    # ------------------------------------------------------------------

    actor_obs = ObservationGroupCfg(
        concatenate_terms=True,
        enable_corruption=False,
        terms={
            "base_lin_vel": ObservationTermCfg(
                func=envs_mdp.base_lin_vel,
            ),
            "base_ang_vel": ObservationTermCfg(
                func=envs_mdp.base_ang_vel,
            ),
            "projected_gravity": ObservationTermCfg(
                func=envs_mdp.projected_gravity,
            ),
            "joint_pos": ObservationTermCfg(
                func=envs_mdp.joint_pos_rel,
                params={
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        joint_names=ROCKY_V2_LEG_JOINTS,
                    ),
                },
            ),
            "joint_vel": ObservationTermCfg(
                func=envs_mdp.joint_vel_rel,
                params={
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        joint_names=ROCKY_V2_LEG_JOINTS,
                    ),
                },
            ),
            "last_action": ObservationTermCfg(
                func=envs_mdp.last_action,
            ),
            "command": ObservationTermCfg(
                func=envs_mdp.generated_commands,
                params={
                    "command_name": "twist",
                },
            ),
        },
    )

    cfg.observations = {
        "actor": actor_obs,
        "critic": copy.deepcopy(actor_obs),
    }

    # ------------------------------------------------------------------
    # ACTIONS
    # ------------------------------------------------------------------

    cfg.actions = {
        "joint_pos": envs_mdp.JointPositionActionCfg(
            entity_name="robot",
            actuator_names=ROCKY_V2_LEG_JOINTS,
            # Keep the base-mounted shoulder sweep conservative for clearance.
            # Give joints 5–9 enough travel to produce a visible lift during swing.
            scale={
                **{f"joint_{index}": 0.25 for index in range(5)},
                **{name: 0.60 for name in PROXIMAL_LIFT_JOINT_NAMES},
                **{name: 0.25 for name in DISTAL_FOLD_JOINT_NAMES},
            },
            use_default_offset=True,
        ),
    }

    # ------------------------------------------------------------------
    # TERRAIN
    # ------------------------------------------------------------------

    cfg.scene.terrain = TerrainEntityCfg(
        terrain_type="plane",
    )
    cfg.scene.spec_fn = _configure_rocky_floor

    cfg.curriculum = {}

    # ------------------------------------------------------------------
    # COMMANDS (Gentle start)
    # ------------------------------------------------------------------

    cfg.commands["twist"].ranges.lin_vel_x = (0.08, 0.14)
    cfg.commands["twist"].rel_standing_envs = 0.0
    cfg.commands["twist"].ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands["twist"].ranges.ang_vel_z = (0.0, 0.0)

    # ------------------------------------------------------------------
    # EVENTS
    # ------------------------------------------------------------------

    cfg.events = {
        "reset_scene": EventTermCfg(
            func=event_fns.reset_scene_to_default,
            mode="reset",
        ),
    }

    # ------------------------------------------------------------------
    # TERMINATIONS
    # ------------------------------------------------------------------

    cfg.terminations = {
        "time_out": TerminationTermCfg(
            func=envs_mdp.time_out,
            time_out=True,
        ),
        "bad_orientation": TerminationTermCfg(
            func=envs_mdp.bad_orientation,
            params={"limit_angle": RECOVERY_TILT_LIMIT_RAD},  # 20 degree recovery cutoff
        ),
        "collapse": TerminationTermCfg(
            func=terminate_low_base,
            params={"min_height": 0.05},
        ),
        "body_contact": TerminationTermCfg(
            func=terminate_body_contact,
            params={"force_threshold": 15.0},
        ),
        "worm_gear_contact": TerminationTermCfg(
            func=terminate_worm_ground_contact,
        ),
    }

    # ------------------------------------------------------------------
    # REWARDS
    # ------------------------------------------------------------------

    cfg.rewards = {
        "track_linear_velocity": RewardTermCfg(
            func=reward_track_lin_vel_xy,
            weight=10.0,
            params={"command_name": "twist", "std": 0.15},
        ),
        "forward_progress": RewardTermCfg(
            func=reward_forward_progress,
            weight=8.0,
            params={"command_name": "twist", "command_threshold": 0.03, "max_speed": 0.18},
        ),
        "track_angular_velocity": RewardTermCfg(
            func=reward_track_ang_vel_z,
            weight=3.0,  # Raised from 1.5, proportional to linear velocity change
            params={"command_name": "twist", "std": 0.5},
        ),
        "upright": RewardTermCfg(
            func=reward_upright_posture,
            weight=2.5,
        ),
        "tilt_excess": RewardTermCfg(
            func=reward_tilt_excess,
            weight=-8.0,
        ),
        "base_height": RewardTermCfg(
            func=reward_base_height,
            weight=1.5,
            params={"target_height": ROCKY_V2_BASE_HEIGHT, "tolerance": 0.05},
        ),
        "ang_vel_xy_l2": RewardTermCfg(
            func=reward_ang_vel_xy_l2,
            weight=-0.15,
        ),
        "action_rate_l2": RewardTermCfg(
            func=envs_mdp.action_rate_l2,
            weight=-0.03,
        ),
        "joint_acc_l2": RewardTermCfg(
            func=envs_mdp.joint_acc_l2,
            weight=-5.0e-7,
        ),
        "dof_pos_limits": RewardTermCfg(
            func=envs_mdp.joint_pos_limits,
            weight=-1.0,
        ),
        "foot_contact": RewardTermCfg(
            func=reward_foot_contact,
            weight=1.5,
        ),
        "foot_side_contact": RewardTermCfg(
            func=reward_foot_side_contact,
            weight=-2.0,
        ),
        "foot_support": RewardTermCfg(
            func=reward_foot_support,
            weight=12.0,
            params={"min_support": 3},
        ),
        "foot_cycle_balance": RewardTermCfg(
            func=reward_foot_cycle_balance,
            weight=-10.0,
            params={
                "max_swing_fraction": 0.32,
                "min_swing_fraction": 0.18,
                "history_decay": 0.98,
                "penalty_scale": 4.0,
            },
        ),
        "simultaneous_swing": RewardTermCfg(
            func=reward_simultaneous_swing,
            weight=-3.0,
            params={"max_swing_feet": 2},
        ),
        "foot_lift": RewardTermCfg(
            func=reward_foot_lift,
            weight=4.0,
            params={
                "min_air_time": 0.05,
                "max_air_time": 0.6,
                "min_clearance": 0.05,
                "target_clearance": 0.06,
                "min_support": 3,
                "target_lift_angle": 0.55,
                "lift_joint_bonus": 2.0,
                "min_lift_share": 0.18,
                "lift_balance_penalty_scale": 0.75,
                "wrong_direction_penalty_scale": 0.5,
                "stance_prelift_bonus_scale": 1.5,
                "stance_wrong_direction_penalty_scale": 1.0,
                "command_name": "twist",
                "command_threshold": 0.02,
            },
        ),
        "undesired_contacts": RewardTermCfg(
            func=reward_undesired_contacts,
            weight=-2.2,  # Softened penalty
        ),
        "interlimb_contact": RewardTermCfg(
            func=reward_interlimb_contact,
            weight=-12.0,
        ),
        "knee_outward_pose": RewardTermCfg(
            func=reward_knee_outward_pose,
            weight=-10.0,
            params={
                "target_radius_per_leg": (0.220, 0.160, 0.170, 0.240, 0.240),
                "radial_tolerance": 0.020,
                "tangential_tolerance": 0.015,
                "tangential_weight": 1.5,
            },
        ),
        "distal_joint_fold": RewardTermCfg(
            func=reward_distal_joint_fold,
            weight=-4.0,
            params={"fold_start": 0.45},
        ),
        "worm_ground_contact": RewardTermCfg(
            func=reward_worm_ground_contact,
            weight=-4.0,
        ),
    }

    # ------------------------------------------------------------------
    # SIMULATION
    # ------------------------------------------------------------------

    cfg.sim = replace(
        cfg.sim,
        nconmax=1000,
        njmax=5000,
        mujoco=MujocoCfg(
            timestep=0.005,
            integrator="implicitfast",
            impratio=10.0,
            cone="elliptic",
            iterations=10,
            ls_iterations=20,
        ),
    )

    cfg.decimation = 4
    cfg.episode_length_s = 30.0

    # ------------------------------------------------------------------
    # VIEWER
    # ------------------------------------------------------------------

    cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.WORLD,
        lookat=(0.0, 0.0, 0.2),
    )

    # ------------------------------------------------------------------
    # TRAINING
    # ------------------------------------------------------------------

    cfg.scene.num_envs = 256
    cfg.scene.env_spacing = 2.0

    # ------------------------------------------------------------------
    # PLAY
    # ------------------------------------------------------------------

    if play:
        cfg.scene.num_envs = 1
        cfg.viewer.distance = 2.0
        cfg.viewer.elevation = -25.0
        cfg.viewer.azimuth = 135.0

        cfg.commands["twist"].ranges.lin_vel_x = (0.08, 0.14)
        cfg.commands["twist"].rel_standing_envs = 0.0
        cfg.commands["twist"].ranges.lin_vel_y = (0.0, 0.0)
        cfg.commands["twist"].ranges.ang_vel_z = (0.0, 0.0)

    return cfg
