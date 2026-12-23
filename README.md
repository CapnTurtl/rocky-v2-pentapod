# Rocky V2 Pentapod

Rocky is my five-legged robot. I designed the robot and wrote its URDF; this repo holds the MuJoCo model and the reinforcement-learning task I’ve been using to teach it to walk.

The idea came from Rocky, the pentapod robot in *Project Hail Mary*. I wanted to build my own five-legged machine and see if reinforcement learning could discover a steady, useful gait for it. The design has five articulated limbs, claws and grippers at the feet, and protected worm gear parts that should never touch the ground.

## Training progress

[![Rocky V2 across six saved training stages](media/rocky-v2-training-stages.jpg)](media/rocky-v2-training-progress.mp4)

[Watch the 30-second progress video](media/rocky-v2-training-progress.mp4). It shows selected checkpoints from iteration 14,050 through 22,249; each stage is replayed in the same MuJoCo scene.

The goal is a smooth forward gait with all five legs contributing. I’m tuning foot lift, body stability, knee clearance, and claw contact at the tips. The policy can move forward in simulation, but the gait is still uneven and needs more work.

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
