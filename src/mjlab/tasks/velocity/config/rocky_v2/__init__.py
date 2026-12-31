from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import rocky_v2_velocity_env_cfg
from .imitation import TASK, WaveRunner, imitation_agent, imitation_env
from .rl_cfg import rocky_v2_ppo_runner_cfg
from .terrain import CHALLENGE_TASK, terrain_agent, terrain_env
from .terrain import TASK as TERRAIN_TASK

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Rocky-V2",
  env_cfg=rocky_v2_velocity_env_cfg(),
  play_env_cfg=rocky_v2_velocity_env_cfg(play=True),
  rl_cfg=rocky_v2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id=TASK,
  env_cfg=imitation_env(),
  play_env_cfg=imitation_env(play=True),
  rl_cfg=imitation_agent(),
  runner_cls=WaveRunner,
)

register_mjlab_task(
  task_id=TERRAIN_TASK,
  env_cfg=terrain_env(),
  play_env_cfg=terrain_env(play=True),
  rl_cfg=terrain_agent(),
  runner_cls=WaveRunner,
)

register_mjlab_task(
  task_id=CHALLENGE_TASK,
  env_cfg=terrain_env(challenge=True),
  play_env_cfg=terrain_env(play=True, challenge=True),
  rl_cfg=terrain_agent(challenge=True),
  runner_cls=WaveRunner,
)
