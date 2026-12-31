# Rocky V2 Pentapod

Seeing Rocky use his grippers as feet in *Project Hail Mary* made me wonder how well that would work on a robot. I designed this pentapod and wrote its URDF to find out. Two legs end in three-finger grippers. The other three have rigid feet.

I’m working on getting all five legs to share the load and land on their tips. Once Rocky can do that reliably, I want to try picking up and placing small objects with the same grippers.

## Walking on uneven ground

[![Rocky V2 walking on the ramp, staggered ridges and rolling terrain in MuJoCo](media/rocky-v2-terrain-770.jpg)](media/rocky-v2-terrain-770.mp4)

**[Watch the 20-second terrain test](media/rocky-v2-terrain-770.mp4)** · [Download MP4](media/rocky-v2-terrain-770.mp4?raw=true) · 1080p · 50 fps · real time

I ran the same walking policy on five surfaces in MuJoCo. Each shot shows four seconds from a separate run. Checkpoint 770 comes from a newer training run that uses inverse kinematics to guide the gait.

| Time | Surface |
| --- | --- |
| 0:00 | Flat ground |
| 0:04 | 8° ramp |
| 0:08 | 5 cm mats |
| 0:12 | 5 cm staggered ridges |
| 0:16 | Rolling terrain with peaks up to 5 cm |

Rocky drifted sideways the most on the ridges. Over the full 30-second run it moved 80 cm forward and 46 cm sideways. On flat ground it moved 140 cm forward and 23 cm sideways.

The gripper fingers are fixed in this simulation. I still want to see how much play in the worm gears affects foot placement.

## Earlier training runs

[Watch the 10-second close-up at iteration 28,799](media/rocky-v2-128-robots-final-iteration-28799.mp4). The policy runs in 128 parallel MuJoCo environments. The camera follows one robot so you can see the legs in detail.

[![Selected MuJoCo checkpoints from iteration 0 through 28,799](media/rocky-v2-progress-iteration-0-to-28799.jpg)](media/rocky-v2-progress-iteration-0-to-28799.mp4)

[Watch the 30-second training progression](media/rocky-v2-progress-iteration-0-to-28799.mp4). It shows six saved checkpoints—0, 4,000, 9,000, 14,050, 24,150, and 28,799—for five seconds each in the same scene. Training resumed and the reward settings changed between runs, so this is a sequence of real milestones rather than one uninterrupted run.

Both clips use the actual MuJoCo simulation, 1920×1080 rendering, and 50 fps. Each frame advances one 20 ms simulation step, so playback is at 1× simulation speed. The progression clip follows one robot across the saved checkpoints while the policy runs in 128 parallel environments. The renderer is in `tools/render_rocky_videos.py`.

At iteration 28,799, Rocky moved forward on the tips of its feet, but Claw1 and Gripper3 barely lifted.

## What’s in the repo

- `src/mjlab/asset_zoo/robots/rocky_v2/`: Rocky V2 MJCF, visual meshes, collision meshes, and actuator setup.
- `src/mjlab/tasks/velocity/config/rocky_v2/`: velocity-tracking environment, rewards, and PPO settings.

## Run the flat-ground task

The commands below start training the earlier flat-ground task in my mjlab fork. The terrain video uses a separate checkpoint.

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
