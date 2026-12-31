"""Matched courses for testing Rocky V2 on mats, slopes and staggered ridges."""

import math

import mujoco
import numpy as np
import torch

from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.sensor import ObjRef, RingPatternCfg, TerrainHeightSensorCfg

from .env_cfgs import _configure_rocky_floor
from .imitation import imitation_agent, imitation_env

TASK = "Mjlab-Velocity-Terrain-Rocky-V2-Imitation"
CHALLENGE_TASK = "Mjlab-Velocity-Terrain50mm-Rocky-V2-Imitation"
STEP_HEIGHT = 0.050
RAMP_DEGREES = 8.0
EXPERIMENT = "rocky_v2_terrain"
LANES = ("flat", "mats", "ramp", "ridges", "waves")
SPACING = 2.4


def add_waves(spec, ground, height):
  """Continuous rolling hills with lateral variation and a smooth entry."""
  length = 3.6
  x, y = np.meshgrid(np.linspace(0, length, 145), np.linspace(-1, 1, 81))
  # The 25 mm samples form a triangulated collision surface. Use the same
  # surface for visualisation and ground clearance, including at the edges.
  phase = 2 * np.pi * x / 0.64 + 0.75 * np.sin(2 * np.pi * y / 0.95)
  hills = 0.5 - 0.31 * np.cos(phase)
  hills += 0.12 * np.sin(2 * np.pi * (x / 0.43 + y / 0.73))
  hills += 0.07 * np.cos(2 * np.pi * (x / 0.37 - y / 0.58))
  edge = np.minimum(np.minimum(x, length - x), 1 - np.abs(y))
  hills *= np.sin(np.pi / 2 * np.clip(edge / 0.24, 0, 1)) ** 2
  hills /= hills.max()
  field = spec.add_hfield(
    name="rocky_waves",
    size=[length / 2, 1.0, height + 0.0005, 0.02],
    nrow=hills.shape[0],
    ncol=hills.shape[1],
    userdata=hills.astype(np.float32).ravel().tolist(),
  )
  ground.add_geom(
    name="waves",
    type=mujoco.mjtGeom.mjGEOM_HFIELD,
    hfieldname=field.name,
    pos=(0.4 + length / 2, LANES.index("waves") * SPACING, -0.0005),
    group=0,
    contype=128,
    conaffinity=95,
    friction=(1.0, 0.005, 0.0001),
    rgba=(0.32, 0.54, 0.46, 1.0),
  )


def add_challenge(spec):
  add_course(spec, challenge=True)


def add_course(spec, challenge=False):
  """Keep every contact surface on the body monitored by the foot sensors."""
  _configure_rocky_floor(spec)
  ground = spec.body("terrain")

  def tile(name, lane, x0, x1, z0, z1, color, offset=0.0, width=2.0):
    # Specify the exact top edge, including when pitched about the Y axis.
    angle = -math.atan2(z1 - z0, x1 - x0)
    depth = max(0.025, max(z0, z1) / (2 * math.cos(angle)) + 0.002)
    ground.add_geom(
      name=name,
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(
        (x0 + x1) / 2 - depth * math.sin(angle),
        lane * SPACING + offset,
        (z0 + z1) / 2 - depth * math.cos(angle),
      ),
      size=(math.hypot(x1 - x0, z1 - z0) / 2, width / 2, depth),
      quat=(math.cos(angle / 2), 0, math.sin(angle / 2), 0),
      contype=128,
      conaffinity=95,
      friction=(1.0, 0.005, 0.0001),
      group=0,
      rgba=(*color, 1.0),
    )

  # No obstacle in lane zero. Each episode has a level start.
  low, high = (STEP_HEIGHT, STEP_HEIGHT) if challenge else (0.006, 0.010)
  rise = 0.50 * math.tan(math.radians(RAMP_DEGREES)) if challenge else 0.025
  tile("mat_a" if challenge else "mat6", 1, 0.40, 0.75, low, low, (0.35, 0.51, 0.50))
  tile("mat_b" if challenge else "mat10", 1, 1.00, 1.32, high, high, (0.31, 0.44, 0.46))
  tile("up", 2, 0.40, 0.90, 0.0, rise, (0.42, 0.51, 0.60))
  tile("down", 2, 0.90, 1.40, rise, 0.0, (0.36, 0.45, 0.53))
  for i, mm in enumerate((4, 8, 6, 10)):
    x = 0.40 + 0.255 * i
    height = STEP_HEIGHT if challenge else mm / 1000
    tile(
      f"ridge{i}",
      3,
      x,
      x + 0.105,
      height,
      height,
      (0.58, 0.48, 0.33),
      0.43 * (-1) ** i,
      1.14,
    )
  add_waves(spec, ground, STEP_HEIGHT if challenge else 0.015)


def reset_on_course(env, env_ids, play=False):
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  # The simulator has separate worlds. All lanes use the same static geometry.
  lane = env_ids % len(LANES)
  if play:
    lane = torch.full_like(lane, 2)
    x = torch.zeros_like(lane, dtype=torch.float32)
  else:
    x = torch.empty_like(lane, dtype=torch.float32).uniform_(-0.035, 0.035)
  env.scene.env_origins[env_ids, 0] = x
  env.scene.env_origins[env_ids, 1] = SPACING * lane
  env.scene.env_origins[env_ids, 2] = 0
  reset_scene_to_default(env, env_ids)


def local_height(env):
  return env.scene.sensors["base_ground"].data.heights[:, 0]


def height_reward(env, target_height, tolerance):
  clearance = local_height(env)
  env.extras["log"]["Metrics/base_ground_height"] = clearance.mean()
  return -((clearance - target_height) / tolerance).square()


def below_ground_limit(env, min_height):
  return local_height(env) < min_height


def terrain_env(play=False, *, challenge=False):
  cfg = imitation_env(play=play)
  cfg.scene.spec_fn = add_challenge if challenge else add_course
  cfg.events["reset_scene"].func = reset_on_course
  cfg.events["reset_scene"].params = {"play": play}
  cfg.scene.sensors = (
    *cfg.scene.sensors,
    TerrainHeightSensorCfg(
      name="base_ground",
      frame=ObjRef(type="body", name="Base_Link", entity="robot"),
      pattern=RingPatternCfg.single_ring(radius=0.06, num_samples=6),
      ray_alignment="world",
      include_geom_groups=(0,),
      exclude_parent_body=True,
      max_distance=1.0,
      reduction="mean",
      debug_vis=False,
    ),
  )
  cfg.rewards["base_height"].func = height_reward
  cfg.terminations["collapse"].func = below_ground_limit
  return cfg


def terrain_agent(*, challenge=False):
  cfg = imitation_agent()
  cfg.experiment_name = EXPERIMENT + "_50mm" if challenge else EXPERIMENT
  return cfg
