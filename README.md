# Rocky V2 Pentapod

Rocky is my five-legged robot. I designed the robot and wrote its URDF; this repo holds the MuJoCo model and the reinforcement-learning task I’ve been using to teach it to walk.

The goal is a steady forward gait with all five legs taking part. The claws and grippers should make the ground contact, while the worm gear parts stay clear of the floor. I’m tuning for controlled foot lift, reasonable body stability, and less inward knee motion.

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

The policy has learned to move forward in simulation, but the gait is still uneven: some legs lift much less than others. This is a simulation project in progress, not a finished walking controller.

Training was run on a laptop with an NVIDIA RTX 3060. The simulated actuator values are provisional and are not measured MG996R specs. The policy has not been validated on the physical robot.

## Credit

The robot design and URDF are mine. The simulation framework is [mjlab](https://github.com/mujocolab/mjlab).
