# Rocky V2 changes

## Camera-guided pickup and recovery

- Added a simulated RGB-D camera and mount, plus a shared worm drive with 15-tooth wheels to model finger play under load.
- Connected GraspNet proposals to the finger geometry and IK checks. Added alternative approaches, stance shifts and object repositioning after missed grasps.
- Added checkpoint 15,152, demonstration collection, behaviour cloning and paired reward-based updates. Training and walking remain separate.
- Published [the paired pilot results](results/pickup-pilot/report.md). Both controllers passed three of eight first attempts. See [pickup notes](docs/PICKUP.md) for limitations and setup.

## Faster manipulation and project documentation

- Added a faster scripted IK demonstration and experimental ES residual controller with animated previews (previous commits).
- Reorganized the main README around current walking and manipulation demos, saved policies, setup and roadmap. Archived the detailed training narrative in docs/HISTORY.md.


## Checkpoint 3029 terrain video

- Replaced the main terrain video with a 10-second, 1080p, 50 fps recording of checkpoint 3029. Five terrain views play together, with two independently controlled robots in each view.
- Preserved the checkpoint 770 video under earlier training runs. Added the renderer and recording measurements. No policy weights or terrain physics were changed for this video.


## Whole-robot IK manipulation

- Added a known-position IK controller and state machine for one gripper, with the other four legs holding the robot's stance. The base and object remain physically free.
- Added grasp confirmation, loss-of-grasp and tilt stops. A raised return waypoint prevents the gripper from disturbing the placed object.
- Enabled sphere rolling friction through six-dimensional contact. Earlier contact settings modeled sliding and torsion but allowed continued rolling after release. The coefficient is provisional, not a measured material property.
- Recorded one successful 39-second test: 50.9 mm lift, four supporting legs maintained, 1.21-degree peak tilt and about 23 mm final position error.
- Kept the terrain policy and checkpoints unchanged. This controller does not use a camera, train a manipulation policy or yet combine walking and grasping.
- Reorganized the README with a project map, separate terrain and manipulation sections, run instructions, test results and next steps.


## Repeating terrain and gripper prototypes

- Continued the full checkpoint 770 for three hours, finishing at 3029. Saved both playback and resumable training files.
- Added repeating terrain tiles and coordinate recentering so the course does not run out. Joint state, velocity and stride phase continue through each wrap. Mats and ridges are 50 mm tall; ramps are 8 degrees; waves vary in height.
- Added lateral-drift penalty weight -0.5 to discourage sideways motion. Existing imitation and walking rewards remain.
- Saved checkpoints atomically every 25 iterations and at the deadline. Progress-file contention on Windows no longer aborts training.
- Corrected finger hinge axes from mesh geometry. Added coupled 0–60 degree opening and approximate 5 mm fingertip play. This is not a calibrated worm transmission.
- Added a scripted supported grasp/lift/place test and a whole-robot 17-action walk/grip environment. No manipulation policy has been trained. The earlier five-second walk/grip compatibility check used checkpoint 770.


## Checkpoint 770 and terrain tests

### Getting the feet level

The two grippers and three rigid feet have different lengths. I set the [starting angles](src/mjlab/asset_zoo/robots/rocky_v2/rocky_v2_constants.py) for each leg separately and lowered the starting height from 333 to 290 mm. This lets the tips reach the floor together without changing the CAD. The standalone model keeps its floor. In mjlab I remove that plane so the terrain sensor and the feet use the same surface.

### Teaching a stride

One leg was doing most of the reaching while others tucked under the chassis. I used [inverse kinematics](tools/rocky_reference_wave.py) to make a two-second reference stride in leg order 1, 3, 5, 2, 4. The target lift is 70 mm. The actual height depends on contact and servo response.

The [imitation task](src/mjlab/tasks/velocity/config/rocky_v2/imitation.py) adds 21 timing inputs to the original 57 observations. I fitted the earlier actor to the demonstration, restarted the iteration counter, then fine-tuned it with PPO. The actor chooses all 15 joint targets during playback. The IK solver only makes the training example.

### Reward changes

These are the [configured weights](src/mjlab/tasks/velocity/config/rocky_v2/env_cfgs.py) compared with the previous published setup. Each term has its own scale.

| Term | Before | Now | Why |
| --- | ---: | ---: | --- |
| Velocity tracking | 12 | 10 | Allow slower steps during weight transfer |
| Forward progress | 6 | 8 | Favor sustained travel |
| Excess tilt | −5 | −8 | Reduce large body rolls |
| Foot cycle imbalance | −6 | −10 | Discourage leaving one leg planted |
| Knee position outside the preferred stance | −4 | −10 | Keep knees from folding toward the chassis |
| Distal joint folding | −1.5 | −4 | Discourage using the elbow alone to lift the foot |
| Wave imitation | — | 18 | Match both target angles and measured poses during imitation training |

### Testing beyond flat ground

I tested the same flat-ground policy on five [courses](src/mjlab/tasks/velocity/config/rocky_v2/terrain.py) to see where the gait breaks down. Terrain training uses height above the local surface so climbing a ramp does not count as standing too tall.

In the [30-second tests](results/terrain50_770.json), the ridges produced the most sideways drift (46 cm) and the largest peak tilt (13.9°). These are single simulated trials. The gripper fingers are still rigid and worm gear backlash remains untested.
