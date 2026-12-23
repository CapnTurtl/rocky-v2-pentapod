# Rocky V2 Pentapod

Rocky is my five-legged robot. I designed the robot and wrote its URDF; this repo holds the MuJoCo model and reinforcement-learning task I’ve been using to teach it to walk.

The idea came from Rocky, the pentapod robot in *Project Hail Mary*. I’m exploring whether a gripper can also work as a reliable foot: two limbs have grippers at their ends, while the other three have regular feet. The first goal is a steady walking gait that uses all five limbs and makes useful contact at the feet. If that works, a later stage will explore simple pick-and-place manipulation with the grippers. This is still early-stage simulation work.

## Training progress

[![Rocky V2 across saved policies from iteration 0 to 22,249](media/rocky-v2-training-stages-full.jpg)](media/rocky-v2-training-progress-full.mp4)

[Watch the 40-second progress video](media/rocky-v2-training-progress-full.mp4). It replays selected saved checkpoints from iteration 0 through 22,249 in the same MuJoCo scene. Training was resumed and reward settings were tuned between checkpoints, so this shows milestones across the project rather than one uninterrupted run.

The current goal is a smooth forward gait with all five legs contributing, modest foot lift, stable body posture, and contact near the claw or foot tips. The policy can move forward in simulation, but the gait is still uneven and needs more work.

## What’s in the repo

- `src/mjlab/asset_zoo/robots/rocky_v2/`: Rocky V2 MJCF, visual meshes, collision meshes, and actuator setup.
- `src/mjlab/tasks/velocity/config/rocky_v2/`: velocity-tracking environment, rewards, and PPO settings.

## Run the current integration

The task is integrated with mjlab in my fork. To run that version:

```bash
git clone https://github.com/CapnTurtl/mjlab.git
cd mjlab
git switch rocky-v2-project
uv run list-envs
uv run train Mjlab-Velocity-Flat-Rocky-V2
```

## Current state

This is a simulation project in progress, not a finished walking controller.

Training was run on a laptop with an NVIDIA RTX 3060. The simulated actuator values are provisional and are not measured MG996R specs. The policy has not been validated on the physical robot.

## Credit

The robot design and URDF are mine. The simulation framework is [mjlab](https://github.com/mujocolab/mjlab).
