"""Rocky V2 imitation learning from the recorded two-second wave gait."""

import math
from pathlib import Path

import numpy as np
import torch

from mjlab.managers import ObservationTermCfg, RewardTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import rocky_v2_velocity_env_cfg
from .rl_cfg import rocky_v2_ppo_runner_cfg

TASK = "Mjlab-Velocity-Flat-Rocky-V2-Imitation"
EXPERIMENT = "rocky_v2_imitation"
REFERENCE = Path(__file__).with_name("rocky_wave.npz")
PERIOD = 100  # 2 s at 50 Hz
HARMONICS = 10
SPEED = 0.045  # m/s, used in the recorded demonstration
CLOCK_SIZE = 2 * HARMONICS + 1


def gait_time(steps, offset=0):
    """Match the recording's initial hold and smooth transition to walking."""
    elapsed = steps - 20
    ramp = 0.5 - 0.5 * torch.cos(math.pi * (elapsed.float() / 40).clamp(0, 1))
    return (elapsed + offset) % PERIOD, ramp.unsqueeze(-1)


def encode_clock(steps, offset=0):
    """Periodic inputs independent of the robot, policy and demonstration data."""
    phase, ramp = gait_time(steps, offset)
    harmonics = torch.arange(1, HARMONICS + 1, device=steps.device)
    args = (phase[:, None] * harmonics).float() * (2.0 * math.pi / PERIOD)
    return torch.cat((ramp * args.sin(), ramp * args.cos(), ramp), dim=1)


def reset_clock(env, env_ids):
    if not hasattr(env, "_wave_offset"):
        env._wave_offset = torch.zeros_like(env.episode_length_buf)
    env._wave_offset[env_ids] = torch.randint_like(
        env._wave_offset[env_ids], high=PERIOD
    )


def clock_obs(env):
    return encode_clock(env.episode_length_buf, getattr(env, "_wave_offset", 0))


def match_wave(env):
    """Compare actual joint positions and requested angles to the teacher.

    The actor sees only proprioception, command and phase. No reference
    commands are added to its outputs, and play does not need the recording.
    """
    if not hasattr(env, "_wave_reference"):
        with np.load(REFERENCE, allow_pickle=False) as demo:
            targets = demo["cycle"]
            # Frame j is the measured pose following action j. The first
            # complete settled cycle starts at index 120, phase zero.
            poses = demo["qpos"][120:120 + PERIOD, 7:]
        robot = env.scene["robot"]
        term = env.action_manager.get_term("joint_pos")
        if tuple(term.target_names) != tuple(robot.joint_names):
            raise ValueError("Rocky joint and action ordering differ")
        default = robot.data.default_joint_pos[:1]
        env._wave_reference = (
            torch.as_tensor(targets, device=env.device, dtype=default.dtype) - default,
            torch.as_tensor(poses, device=env.device, dtype=default.dtype) - default,
            term.scale,
        )
    targets, poses, scales = env._wave_reference
    phase, ramp = gait_time(env.episode_length_buf - 1, env._wave_offset)
    robot = env.scene["robot"]
    angles = robot.data.joint_pos - robot.data.default_joint_pos
    err = angles - poses[phase] * ramp
    cmd_err = env.action_manager.action * scales - targets[phase] * ramp
    env.extras["log"]["Metrics/wave_joint_rmse_deg"] = torch.rad2deg(
        err.square().mean().sqrt()
    )
    env.extras["log"]["Metrics/wave_target_rmse_deg"] = torch.rad2deg(
        cmd_err.square().mean().sqrt()
    )
    pose = torch.exp(-err.square().view(-1, 5, 3).mean(-1) / 0.085**2)
    cmd = torch.exp(-cmd_err.square().view(-1, 5, 3).mean(-1) / 0.065**2)
    return (0.6 * pose + 0.4 * cmd).mean(dim=1)


def imitation_env(play=False):
    cfg = rocky_v2_velocity_env_cfg(play=play)
    if abs(cfg.sim.mujoco.timestep * cfg.decimation - 0.02) > 1.0e-8:
        raise ValueError("The Rocky reference requires a 50 Hz control rate")
    for group in cfg.observations.values():
        group.terms["gait_clock"] = ObservationTermCfg(func=clock_obs)
    cfg.commands["twist"].ranges.lin_vel_x = (SPEED, SPEED)
    # The generic forward-only sampler enforces at least 0.30 m/s.
    # This imitation task already issues a forward-only command at 0.045 m/s.
    cfg.commands["twist"].rel_forward_envs = 0.0
    cfg.commands["twist"].rel_heading_envs = 0.0
    # Score a full stride at the teacher's pace. Leave the original weights.
    cfg.rewards["forward_progress"].params["max_speed"] = SPEED
    # The reference needs about 36 mm of lateral knee travel during a step.
    cfg.rewards["knee_outward_pose"].params["tangential_tolerance"] = 0.036
    if not play:
        cfg.events["wave_clock"] = EventTermCfg(func=reset_clock, mode="reset")
        cfg.rewards["wave_imitation"] = RewardTermCfg(func=match_wave, weight=18.0)
    return cfg


def imitation_agent():
    cfg = rocky_v2_ppo_runner_cfg()
    cfg.experiment_name = EXPERIMENT
    cfg.logger = "tensorboard"
    cfg.save_interval = 25
    cfg.algorithm.learning_rate = 1.0e-5
    cfg.algorithm.schedule = "fixed"
    cfg.algorithm.num_learning_epochs = 3
    cfg.algorithm.entropy_coef = 0.0001
    cfg.actor.distribution_cfg["init_std"] = 0.025
    cfg.actor.distribution_cfg["std_range"] = (0.012, 0.055)
    return cfg


class WaveRunner(VelocityOnPolicyRunner):
    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        # Preserve the transferred observation scaling during fine tuning.
        # Vary the wave phase per robot, keeping the smooth start at reset.
        self.alg.get_policy().obs_normalizer.until = 1
        super().learn(num_learning_iterations, init_at_random_ep_len=False)
