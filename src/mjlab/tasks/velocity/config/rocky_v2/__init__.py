from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import rocky_v2_velocity_env_cfg
from .rl_cfg import rocky_v2_ppo_runner_cfg

register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Rocky-V2",
    env_cfg=rocky_v2_velocity_env_cfg(),
    play_env_cfg=rocky_v2_velocity_env_cfg(play=True),
    rl_cfg=rocky_v2_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
