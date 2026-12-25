# Rocky V2 Pentapod

Rocky is my five-legged robot. I designed the robot and wrote its URDF; this repo holds the MuJoCo model and reinforcement-learning task I’ve been using to teach it to walk.

The idea came from Rocky, the pentapod robot in *Project Hail Mary*. I’m exploring whether a gripper can also work as a reliable foot: two limbs have grippers at their ends, while the other three have regular feet. The first goal is a steady walking gait that uses all five limbs and makes useful contact at the feet. If that works, a later stage will explore simple pick-and-place manipulation with the grippers. This is still early-stage simulation work.

## Videos

[Watch the 10-second close-up of the final gait](media/rocky-v2-128-robots-final-iteration-28799.mp4). The policy runs in 128 parallel MuJoCo environments; the camera follows one robot closely so its legs are visible in detail.

[![Selected MuJoCo checkpoints from iteration 0 through 28,799](media/rocky-v2-progress-iteration-0-to-28799.jpg)](media/rocky-v2-progress-iteration-0-to-28799.mp4)

[Watch the 30-second training progression](media/rocky-v2-progress-iteration-0-to-28799.mp4). It shows six saved checkpoints—0, 4,000, 9,000, 14,050, 24,150, and 28,799—for five seconds each in the same scene. Training resumed and the reward settings changed between runs, so this is a sequence of real milestones rather than one uninterrupted run.

Both clips use the actual MuJoCo simulation, 1920×1080 rendering, and 50 fps. Each frame advances one 20 ms simulation step, so playback is at 1× simulation speed. The progression clip follows one robot across the saved checkpoints while the policy runs in 128 parallel environments. The renderer is in `tools/render_rocky_videos.py`.

The current goal is a smooth forward gait with all five legs contributing, modest foot lift, stable body posture, and contact near the claw or foot tips. The final checkpoint moves forward and uses the foot tips, but Claw1 and Gripper3 still barely lift, so the gait remains uneven.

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
