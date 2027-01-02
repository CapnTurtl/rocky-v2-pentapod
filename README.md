# Rocky V2 Pentapod

Inspired by Rocky's grippers in *Project Hail Mary*, I designed this five-legged robot to investigate how the same limbs can work as feet and hands. Two legs have three-finger grippers and three have rigid feet. The CAD and URDF are my own design.

[Walking](#walking) · [Manipulation](#manipulation) · [Quick start](#quick-start) · [Repository guide](#repository-guide) · [Roadmap](#roadmap)

## Walking

[![Checkpoint 3029 — ten robots across five terrains](media/rocky-v2-terrain-3029.gif)](media/rocky-v2-terrain-3029.mp4?raw=true)

[Full-resolution video](media/rocky-v2-terrain-3029.mp4?raw=true) · 10 seconds · 1080p · 50 fps · real-time simulation

Checkpoint **3029** is the latest saved walking policy. I continued PPO training from checkpoint 770 for three hours with 128 parallel environments. The video shows ten independent rollouts across flat ground, mats, 8° ramps, 5 cm ridges and waves.

Early reinforcement learning produced uneven stepping and inward-folding legs. I adjusted the rewards for forward motion, foot lift, balanced stepping and body stability. The main improvement came from fitting the earlier policy to an inverse-kinematics (IK) reference stride, then continuing PPO training. The trained network receives 78 observations and outputs 15 joint targets. The latest terrain run adds repeating courses and a sideways-drift penalty.

- [Reward weights, IK transfer, training history and earlier videos](docs/HISTORY.md#how-the-walking-policy-developed)
- [Terrain design and resume instructions](tools/TERRAIN_RUN.md)
- [Checkpoint 3029 recording measurements](results/terrain3029_video.json)

## Manipulation

[![Faster whole-robot pick-and-place](media/whole_body_pick_place_fast.gif)](media/whole_body_pick_place_fast.mp4?raw=true)

[Full video](media/whole_body_pick_place_fast.mp4?raw=true)

One gripper reaches toward a known object position while the other four legs hold the stance. IK calculates joint targets and a state machine sequences approach, grasp, lift, placement, release and return to stance. The gripper model uses corrected hinge axes, a 60° opening range and approximately 5 mm of fingertip play.

| 50 g sphere test | Original IK | Faster IK |
| --- | ---: | ---: |
| Minimum supporting legs | 4 | 4 |
| Lift | 50.9 mm | 51.4 mm |
| Peak body tilt | 1.21° | 1.02° |
| Final placement error | ~23 mm | ~19 mm |
| Phase duration scale | 100% | 80% |

These are individual simulation tests using known object positions. Contact checks use simulator measurements and friction and actuator parameters are provisional.

[Original result](results/whole_body_pick_place.json) · [Faster result](tools/manipulation/whole_body_result_fast.json) · [Manipulation guide](tools/manipulation/README.md)

<details>
<summary>Gripper bench test and experimental residual learning</summary>

![Supported gripper lifting a sphere](media/bench_lift.png)

The supported bench verified three-finger grasping and placement. A separate evolution-strategy experiment learns small joint and grip corrections to the scripted controller. Early sphere, box and cylinder tests reported success; improvement over the scripted baseline remains unverified.

[Residual experiment video](media/residual_es_sphere_snapshot.mp4?raw=true) · [Pair-4 snapshot](policies/gripper_residual_snapshot.npz) · [Experiment notes](tools/manipulation/README.md#faster-ik-and-experimental-es-residual)

</details>

## Quick start

Install Git and uv. Run these commands from the Rocky repository root to use the tested mjlab revision.

~~~bash
git clone https://github.com/mujocolab/mjlab.git ../mjlab-rocky
git -C ../mjlab-rocky checkout 8ee51fbcf806a7419189f706d9e394cbeb7790fa
uv run --no-project python -c "import shutil; shutil.copytree('src', '../mjlab-rocky/src', dirs_exist_ok=True)"
uv run --project ../mjlab-rocky python tools/view_endless.py policies/rocky-terrain-3029.pt
~~~

Press **1–5** to change terrain, **R** to restart and **Space** to pause.

Original whole-robot pick-and-place viewer:

~~~bash
uv run --project ../mjlab-rocky python tools/manipulation/whole_body_pick_place.py
~~~

Press **R** to restart and **Space** to pause. The faster demo uses a lightweight standalone environment with its own [tested Windows setup](tools/manipulation/README.md#faster-ik-and-experimental-es-residual).

## Saved policies

| File | Purpose |
| --- | --- |
| [Terrain 3029](policies/rocky-terrain-3029.pt) | Latest walking actor for playback |
| [Terrain 3029 full](policies/rocky-terrain-3029-full.pt) | Actor, critic and optimizer for PPO continuation |
| [Checkpoint 770](policies/rocky-770.pt) | Earlier IK-guided walking actor |
| [Gripper residual snapshot](policies/gripper_residual_snapshot.npz) | Experimental pair-4 correction weights |

## Repository guide

| Path | Contents |
| --- | --- |
| [Robot assets](src/mjlab/asset_zoo/robots/rocky_v2/) | MJCF, meshes and actuator setup |
| [Locomotion tasks](src/mjlab/tasks/velocity/config/rocky_v2/) | Observations, rewards and PPO |
| [Tools](tools/) | Viewers, terrain training, IK references and rendering |
| [Manipulation](tools/manipulation/) | Gripper mechanics, IK, state machines and experiments |
| [Results](results/) | Simulation measurements |
| [Media](media/) | Videos and previews |
| [History](docs/HISTORY.md) | Detailed training development and archive |
| [Changelog](CHANGELOG.md) | Implementation changes |

## Roadmap

- [x] Five-leg assembly and flat-ground walking
- [x] IK-guided PPO and varied terrain training
- [x] Gripper articulation and approximate backlash
- [x] Known-position whole-robot pick-and-place
- [ ] Test reliability across object positions, shapes and weights; add recovery
- [ ] Camera-based localization and integration with walking
- [ ] Multi-limb manipulation and physical validation

Training ran on an RTX 3060 laptop. Walking and manipulation currently run as separate controllers. Hardware deployment will require calibrated actuators, feedback and state estimation.

## Credit

Robot design and URDF by CapnTurtl. Simulation framework: [mjlab](https://github.com/mujocolab/mjlab).
