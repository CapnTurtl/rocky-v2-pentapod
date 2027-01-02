# Rocky V2 — development history

Seeing Rocky use his grippers as feet in *Project Hail Mary* made me wonder how well that would work on a robot. I designed this pentapod and wrote its URDF to find out. Two legs end in three-finger grippers. The other three have rigid feet.

The project now has a learned walking policy and an initial IK-controlled pick-and-place demo. The aim is to use the same limbs for both support and manipulation. Everything here is still being tested in simulation.

[Return to current project overview](../README.md)

## Start here

| Area | Current state | Where to go |
| --- | --- | --- |
| Robot design | Five legs, two three-finger grippers, three rigid feet | [Model and assets](../src/mjlab/asset_zoo/robots/rocky_v2/) |
| Walking | IK-guided PPO; latest saved terrain checkpoint is 3029 | [Latest terrain run](#latest-terrain-run) |
| Manipulation | Known-position IK pick-and-place with four supporting legs | [Whole-robot pick-and-place](#whole-robot-pick-and-place) |
| Gripper mechanics | Coupled opening, corrected hinge axes, approximate backlash | [Gripper experiments](#gripper-experiments) |
| Setup | Install the mjlab overlay before running demos | [Installation and playback](#installation-and-playback) |

**On this page:** [Walking video](#walking-on-uneven-ground) · [Rewards and training history](#how-the-walking-policy-developed) · [Earlier videos](#earlier-training-runs) · [Training](#training) · [Limitations and next steps](#limitations-and-next-steps)

Detailed implementation changes are in the [changelog](../CHANGELOG.md). Test measurements are in [results](../results/).

## Walking on uneven ground

[![Ten Rocky V2 robots on five terrains at checkpoint 3029](../media/rocky-v2-terrain-3029.gif)](../media/rocky-v2-terrain-3029.mp4)

[Download GIF](../media/rocky-v2-terrain-3029.gif?raw=1) | **[Checkpoint 3029 video file (download to watch)](../media/rocky-v2-terrain-3029.mp4)** · [Download MP4](../media/rocky-v2-terrain-3029.mp4?raw=true) · 10 seconds · 1080p · 50 fps · 1× simulation speed

Five views play simultaneously, with two independently simulated robots per terrain: flat ground, 5 cm mats, an 8° ramp, 5 cm ridges and waves. All ten use the saved checkpoint **3029**. The views are combined for readability; these are separate physics rollouts, not ten interacting robots in a shared scene.

Each frame advances the simulations by 20 ms. The clip begins after one second of settling and shows the actual policy controlling the joints. The grippers remain closed and rigid in this walking model. Articulated grippers and approximate backlash are tested separately in the manipulation demos.

The [rendering script](../tools/render_terrain_3029.py) and [recording measurements](../results/terrain3029_video.json) are included. This short clip is a demonstration, not a long-duration terrain evaluation.

## How the walking policy developed

### Learning through trial and error

I started with reinforcement learning (RL) in MuJoCo. The policy receives joint angles, body motion and a movement command, then chooses targets for the 15 leg joints. Each attempt earns a score. Training adjusts the neural network to make actions that lead to higher scores more likely.

The first goal was forward movement. Rocky learned to move, but one limb often did most of the reaching while others stayed planted or folded inward. That made the reward design a big part of the project. I added and tuned terms for lifting feet, sharing the stepping between legs, keeping the knees outside the chassis and limiting excessive tilt.

### What the weights mean

A reward weight multiplies one part of the score. Increasing it makes that term count more during training. These are settings I choose, while the neural network's own weights are learned from experience. The numbers below show some of the changes from the earlier published setup to the current configuration.

| What I wanted | Earlier weight | Current weight | Reason for the change |
| --- | ---: | ---: | --- |
| Match the requested walking speed | 12 | 10 | Give the policy more room to improve its stance |
| Make forward progress | 6 | 8 | Keep rewarding useful travel |
| Avoid excessive body tilt | −5 | −8 | Discourage large rolls during a step |
| Share stepping between all five legs | −6 | −10 | Discourage leaving some legs planted |
| Keep knees near the intended outward stance | −4 | −10 | Reduce bunching under the chassis |
| Avoid excessive bending at the end of a leg | −1.5 | −4 | Encourage the upper limb to contribute to lifting |

Other terms reward foot lift and supporting contact, and penalize abrupt commands, limb collisions and worm gear contact with the floor. These numbers are multipliers, so their sizes alone do not tell the whole story. Each term measures something different and has its own range. A penalty also expresses a preference, rather than guaranteeing that a movement will never happen.

### The improvement with IK and the earlier policy

Reward tuning helped, but the earlier runs still produced uneven stepping. The biggest improvement came from using inverse kinematics (IK) to build an example stride. IK calculates joint angles that put the feet along a chosen path. I used it to make a two-second cycle in which the legs take turns lifting, accounting for the different lengths of the grippers and rigid feet.

I then used the previous RL checkpoint as the starting point, fitted its actor to that demonstration, and continued training with PPO. A new imitation reward, weighted at **18**, encourages agreement with the demonstrated joint poses and commands alongside the walking rewards. Timing inputs tell the policy where it is in the stride.

That is the run behind checkpoint **770**. Its counter restarted after the transfer, so 770 does not include all the earlier training. During playback, the learned policy chooses the joint targets directly. The IK demonstration provided the training example.

The resulting gait is much more coordinated in the videos, and the same policy can make progress on the five test surfaces above. There is still sideways drift, especially on the ridges, and the physical robot has yet to be tested. The [changelog](../CHANGELOG.md) and [reward configuration](../src/mjlab/tasks/velocity/config/rocky_v2/env_cfgs.py) contain the implementation details.

## Latest terrain run

The three-hour terrain run finished at **checkpoint 3029**, continuing from the full checkpoint 770. It used 128 simulated robots across flat ground, mats, ramps, ridges and waves. The courses repeat as the robot moves, so it can keep walking without reaching the end. Training episodes still last 90 seconds. A small sideways-drift penalty was added to the existing walking rewards.

The [playback checkpoint](../policies/rocky-terrain-3029.pt) and [full training checkpoint](../policies/rocky-terrain-3029-full.pt) are saved. The full version includes the training state needed to resume. The main five-terrain video above now shows checkpoint 3029. Earlier videos below retain their original checkpoint labels.

After installing the mjlab overlay as described below, open the latest policy with:

```bash
uv run --project ../mjlab-rocky python tools/view_endless.py policies/rocky-terrain-3029.pt
```

Press 1–5 to switch terrain, R to restart and Space to pause.

## Whole-robot pick-and-place

The first whole-robot manipulation demo uses **IK and a state machine**, with the object's position supplied by the simulator. One gripper reaches while the other four legs hold their standing joint targets. The body is free to move: there is no support stand, base weld or attachment holding the object to the fingers.

The sequence is **brace → raise → open → approach → lower → grasp → lift → move → place → release → withdraw → return to stance**. It checks for a grasp before lifting and stops on excessive tilt or a lost grasp. A raised return waypoint keeps the fingers clear of the released object.

| Measurement | First successful test |
| --- | ---: |
| Object | 50 g sphere, 50 mm diameter |
| Object lift | 50.9 mm |
| Maximum base tilt | 1.21° |
| Supporting legs in contact throughout manipulation | 4 |
| Final placement error | About 23 mm, within a 25 mm tolerance |

This is one deterministic test with a nearby object. It does not establish reliability across object positions, shapes or physical hardware. The sphere uses provisional rolling friction; finger backlash is still included. Grasp checks currently read simulator contacts, so equivalent sensing must be addressed before deployment.

```bash
uv run --project ../mjlab-rocky python tools/manipulation/whole_body_pick_place.py
```

Press **Space** to pause and **R** to restart. Add `--test` to run without the viewer and save a report next to the script. See the [recorded result](../results/whole_body_pick_place.json), [controller](../tools/manipulation/whole_body_pick_place.py) and [manipulation notes](../tools/manipulation/README.md).

This demo does not run the walking policy or train an RL policy. Walking and manipulation are separate controllers for now.

## Gripper experiments

I also started a separate gripper experiment. The fingers open up to 60 degrees with corrected axle positions and approximately 5 mm of fingertip play. A scripted test uses the actual gripper geometry to grip, lift and place a 50 g sphere. This is a supported bench test, not a trained manipulation policy. The worm ratio and physical actuator behaviour still need calibration.

![Supported gripper lifting the test sphere](../media/bench_lift.png)

```bash
uv run --project ../mjlab-rocky python tools/manipulation/view_pick_place.py
```

The [manipulation notes](../tools/manipulation/README.md) explain the supported test and the separate 17-action walking/gripping prototype. The terrain policy still walks with rigid, closed grippers.

## Earlier training runs

### Earlier terrain test — checkpoint 770

[![Rocky V2 walking on the ramp, staggered ridges and rolling terrain in MuJoCo](../media/rocky-v2-terrain-770.gif)](../media/rocky-v2-terrain-770.mp4)

**[Watch the 20-second terrain test](../media/rocky-v2-terrain-770.mp4)** · [Download MP4](../media/rocky-v2-terrain-770.mp4?raw=true) · 1080p · 50 fps · real time

I ran the same walking policy on five surfaces in MuJoCo. Each shot shows four seconds from a separate run. Checkpoint 770 comes from a newer training run that uses inverse kinematics to guide the gait.

| Time | Surface |
| --- | --- |
| 0:00 | Flat ground |
| 0:04 | 8° ramp |
| 0:08 | 5 cm mats |
| 0:12 | 5 cm staggered ridges |
| 0:16 | Rolling terrain with peaks up to 5 cm |

Rocky drifted sideways the most on the ridges. Over the full 30-second run it moved 80 cm forward and 46 cm sideways. On flat ground it moved 140 cm forward and 23 cm sideways.

The gripper fingers are fixed in this walking video and in the terrain policy. The separate manipulation experiments below include articulated fingers and approximate backlash.


[Watch the 10-second close-up at iteration 28,799](../media/rocky-v2-128-robots-final-iteration-28799.mp4). The policy runs in 128 parallel MuJoCo environments. The camera follows one robot so you can see the legs in detail.

[![Selected MuJoCo checkpoints from iteration 0 through 28,799](../media/rocky-v2-progress-iteration-0-to-28799.gif)](../media/rocky-v2-progress-iteration-0-to-28799.mp4)

[Watch the 30-second training progression](../media/rocky-v2-progress-iteration-0-to-28799.mp4). It shows six saved checkpoints—0, 4,000, 9,000, 14,050, 24,150, and 28,799—for five seconds each in the same scene. Training resumed and the reward settings changed between runs, so this is a sequence of real milestones rather than one uninterrupted run.

Both clips use the actual MuJoCo simulation, 1920×1080 rendering, and 50 fps. Each frame advances one 20 ms simulation step, so playback is at 1× simulation speed. The progression clip follows one robot across the saved checkpoints while the policy runs in 128 parallel environments. The renderer is in `tools/render_rocky_videos.py`.

At iteration 28,799, Rocky moved forward on the tips of its feet, but Claw1 and Gripper3 barely lifted.

## What’s in the repo

- `src/mjlab/asset_zoo/robots/rocky_v2/`: Rocky V2 MJCF, visual meshes, collision meshes, and actuator setup.
- `src/mjlab/tasks/velocity/config/rocky_v2/`: velocity-tracking environment, rewards, and PPO settings.

## Installation and playback

See the [changelog](../CHANGELOG.md) for the gait changes, reward weights and reasons behind them. The [five recorded test results](../results/terrain50_770.json) include tilt, foot use and displacement.

This repo contains the Rocky files that go into mjlab. Start in the root of this repo with Git and uv installed. These commands use a new sibling directory for a clean copy of the mjlab revision I tested.

```bash
git clone https://github.com/mujocolab/mjlab.git ../mjlab-rocky
git -C ../mjlab-rocky checkout 8ee51fbcf806a7419189f706d9e394cbeb7790fa
uv run --no-project python -c "import shutil; shutil.copytree('src', '../mjlab-rocky/src', dirs_exist_ok=True)"
uv run --project ../mjlab-rocky python tools/view_rocky_terrain.py policies/rocky-770.pt
```

Press **1–5** for flat ground, mats, ramp, ridges and waves. **R** resets the run and **Space** pauses it.

To run the same 30-second tests without the viewer, use the command below. It writes trajectories and a JSON summary to `rocky_results/`. Omit `--challenge` for the gentler course.

```bash
uv run --project ../mjlab-rocky python tools/evaluate_rocky_terrain.py policies/rocky-770.pt --challenge
```

## Training

[Generate the IK demonstration](../tools/rocky_reference_wave.py) with the command below. This writes a fresh recording to `rocky_results/` and leaves the bundled training reference alone.

```bash
uv run --project ../mjlab-rocky python tools/rocky_reference_wave.py
uv run --project ../mjlab-rocky train Mjlab-Velocity-Flat-Rocky-V2-Imitation
```

The train command starts from scratch. I started the 770 run by [fitting a previous policy to the demonstration](../tools/fit_rocky_wave.py) before fine-tuning with PPO. The fitting script takes a full 57-input Rocky checkpoint and a run name, then writes a seed under `tools/logs/rocky_v2_imitation/`. The published 770 file contains the actor and observation normalization for playback. Resuming PPO also requires the critic and optimizer state.

The two terrain training tasks are `Mjlab-Velocity-Terrain-Rocky-V2-Imitation` and `Mjlab-Velocity-Terrain50mm-Rocky-V2-Imitation`. The original `Mjlab-Velocity-Flat-Rocky-V2` task is still available.

## Limitations and next steps

This is a simulation project in progress. Neither walking nor manipulation has been validated on the physical robot.

Next steps are to improve placement accuracy, test more object positions and add recovery when a grasp fails. After that, camera-based object estimates can replace simulator coordinates. Combining walking, bracing and manipulation comes before experiments with two limbs holding one object.

IK and conventional control are the starting point for simple manipulation. An experimental evolution-strategy residual has been started on the scripted known-pose controller; it is not a general grasp policy or demonstrated improvement. See [manipulation experiments](../tools/manipulation/README.md#faster-ik-and-experimental-es-residual).

Training was run on a laptop with an NVIDIA RTX 3060. The simulated actuator values are provisional and are not measured MG996R specs. The policy has not been validated on the physical robot.

## More animations

Full-duration GIFs at reduced resolution and frame rate. MP4 links are here or above.

### Close-up at iteration 28,799
![Close-up at iteration 28,799][final] [Download GIF][final]

### Progress to iteration 28,799
![Training progression through iteration 28,799][progress] [Download GIF][progress]

### Terrain checkpoint 770
![Terrain run at checkpoint 770][terrain770] [Download GIF][terrain770]

### Full training progress
![Full training progress][trainfull] [Download GIF][trainfull] | [MP4](../media/rocky-v2-training-progress-full.mp4?raw=1)

### Training progress
![Training progress][train] [Download GIF][train] | [MP4](../media/rocky-v2-training-progress.mp4?raw=1)

[final]: ../media/rocky-v2-128-robots-final-iteration-28799.gif?raw=1
[progress]: ../media/rocky-v2-progress-iteration-0-to-28799.gif?raw=1
[terrain770]: ../media/rocky-v2-terrain-770.gif?raw=1
[trainfull]: ../media/rocky-v2-training-progress-full.gif?raw=1
[train]: ../media/rocky-v2-training-progress.gif?raw=1


## Credit

The robot design and URDF are mine. The simulation framework is [mjlab](https://github.com/mujocolab/mjlab).


