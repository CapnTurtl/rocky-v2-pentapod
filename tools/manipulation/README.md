# Rocky grasping experiments

Start with the [camera-guided pickup guide](../../docs/PICKUP.md) for GraspNet, two-handed IK, retries and training. The earlier bench tests below explain how the gripper model developed. Walking and pickup have separate checkpoints.

## Supported gripper tasks

`bench_env.py` provides `RockyGraspBench(task="grasp")` and `RockyGraspBench(task="pick_place")`. An ideal Cartesian carriage supports one real gripper mesh above a table. The three fingers share an opening command, with corrected gear axle positions and approximately 5 mm total fingertip play.

The four actions move the carriage in x, y and z and set the opening between 0 and 60 degrees. Observations include the gripper and object positions, target offset, object motion, finger angles, backlash angles and finger contacts.

The preliminary score rewards approaching the object, making contact, lifting, moving toward the target and releasing it there. Success requires a previous grasped lift, release, and a settled object on the target for half a second. Pushing an untouched object to the target does not satisfy that condition.

`test_pick_place.py` ran a scripted contact test using a 50 mm diameter, 50 g sphere. All three fingers contacted the sphere. It rose about 9 cm, moved to the target and settled within 6 mm of its center after release. The object has a free joint throughout. There is no object weld or attachment trick. See `bench_test.json` and the stage images.

This test checks the mechanism and task measurements. It is not a learned grasp policy or a hardware validation. The carriage is an ideal support, the finger collision meshes are convex approximations, and the drive gains, payload and friction need physical calibration. The actual worm ratio is not yet modeled. Fingers on one gripper share equal commanded angular travel with individual backlash.

## Whole-robot walking and grasping

`walk_grip_env.py` provides `RockyWalkGrip`. Its 17 actions are the original 15 joint commands followed by one opening command for each gripper. The first 15 keep the walking policy's action scaling. The last two are clipped to a 0–60 degree opening range.

The observation contains the original 78-element locomotion input and a separate task vector with object and target offsets, object velocity, finger angles, backlash angles, contact flags and lift history. This keeps the input to the existing walking actor compatible.

A five-second smoke test with the frozen checkpoint 770 actor, closed grippers and the corrected backlash joints moved the body about 18 cm forward. The robot finished upright. Grasping was not attempted during that test.

This is a native MuJoCo prototype with reset/step methods. It has not yet been registered as a batched mjlab training task. Its simple manipulation rewards will need tuning. An experimental residual has been started; see below.

## Current direction

Use IK and a state machine for simple pick-and-place first. The baseline does not train a grasp policy; the experimental residual run is described below. The next work is placement accuracy, different object poses and recovery, followed by camera-based object estimates and integration with walking. Multi-limb manipulation may later benefit from RL.

The terrain run finished separately at checkpoint 3029. Its model retains closed, rigid grippers so this first terrain adaptation stays compatible with the earlier five-surface baseline. The manipulation prototypes include the articulated fingers and backlash.

## Running the checks

Use the mjlab installation and overlay described in the main README. From the repository root:

```bash
uv run --project ../mjlab-rocky python tools/manipulation/view_pick_place.py
uv run --project ../mjlab-rocky python tools/manipulation/test_pick_place.py
uv run --project ../mjlab-rocky python tools/manipulation/walk_grip_env.py
```

The viewer repeats the scripted sequence at a target 1x simulation speed; Space pauses it. Actual rendering speed depends on the computer. The whole-robot smoke test uses the bundled checkpoint 770. Meshes are located through the installed mjlab package.

## Whole-robot IK pick-and-place prototype

From the repository root, run `uv run --project ../mjlab-rocky python tools/manipulation/whole_body_pick_place.py` for the native MuJoCo viewer, or add `--test` for a headless check. Space pauses; R resets. The script uses known object coordinates, numerical position IK for the three joints of gripper leg 2, and a timed state machine with grasp and balance checks. The other four legs hold their standing joint targets. The chassis remains free and no object attachment or external support force is used.

The first successful 39-second test lifted the 50 g sphere by 50.9 mm, moved and released it, then returned the gripper without disturbing it. All four supporting legs maintained floor contact during manipulation; maximum base tilt was 1.21 degrees. Final placement error was about 23 mm against a 25 mm tolerance. This is one deterministic, nearby-object test, not a general manipulation controller.

The object uses six-dimensional contact with provisional rolling friction (0.001 m), because the previous four-dimensional contact allowed the sphere to roll indefinitely. Finger backlash remains enabled. Initial shoulder sweep is -0.18 radians to keep the standing gripper clear of the object. A raised return waypoint avoids hitting the object after release. Contact verification uses simulation-only contact flags. There is no camera, grasp-force feedback implementation or hardware calibration yet.

Results are saved in `whole_body_result.json`. Next work is placement accuracy, more object poses and explicit recovery. No RL training is started by this demo.

## Faster IK and experimental ES residual

The aim is to shorten the whole-body demonstration and explore small learned corrections while retaining balance checks.
This is simulation research using known object poses, not a hardware-ready or end-to-end grasp policy. There is no vision or demonstrated generalization.

`whole_body_pick_place_fast.py` scales the original phase durations by 0.8 without changing the baseline. The Windows sphere test reported Success, at least four supporting legs, 5.1 cm lift, 1.02 degrees peak tilt and about 19 mm placement error.

`train_residual_es.py` compares positive and negative perturbations across sphere, box and cylinder. A 4 x 26 tanh residual corrects three joint actions and grip, using phase, shape, object offsets, grip and tilt. The score rewards grasp, lift, placement and success, and penalizes tilt and lost support.

`../../policies/gripper_residual_snapshot.npz` is the pair-4 snapshot: weights (4, 26), max absolute value about 0.00085. `../../media/residual_es_sphere_snapshot.mp4` shows it on the scripted controller. Early runs of all three shapes reported Success, but improvement over the baseline has not been established.

The trainer writes `../../policies/gripper_residual_es.npz` after each pair. `--resume` loads it and `--pairs` adds that many pairs. Without resume it starts at zero and overwrites the live checkpoint. Do not run multiple writers; keep a stable snapshot for evaluation.

Tested on Windows with Python 3.14, MuJoCo 4.2.0, NumPy 2.6.0, Pillow 13.0.0 and imageio-ffmpeg 0.8.2 in `.venv-gripper`. The fast helper modules use repository assets without the full mjlab stack. WSL2 syntax checks pass, but Linux runtime and rendering are not yet verified.

From the repository root in PowerShell:
```powershell
py -3.14 -m venv .venv-gripper
.\.venv-gripper\Scripts\python.exe -m pip install mujoco==4.2.0 numpy==2.6.0 pillow==13.0.0 imageio-ffmpeg==0.8.2
.\.venv-gripper\Scripts\python.exe tools\manipulation\whole_body_pick_place_fast.py --test
.\.venv-gripper\Scripts\python.exe tools\manipulation\train_residual_es.py --pairs 1
.\.venv-gripper\Scripts\python.exe tools\manipulation\render_residual_snapshot.py
```

The faster scripted video is `../../media/whole_body_pick_place_fast.mp4`; its metrics are in `whole_body_result_fast.json`.

### Animated previews

**Faster scripted IK/state machine**

![Faster scripted whole-body pick and place](../../media/whole_body_pick_place_fast.gif)

[Download GIF](../../media/whole_body_pick_place_fast.gif?raw=1) | [Full MP4](../../media/whole_body_pick_place_fast.mp4)

**ES residual + scripted IK**

![Early pair-4 ES residual on scripted IK](../../media/residual_es_sphere_snapshot.gif)

[Download GIF](../../media/residual_es_sphere_snapshot.gif?raw=1) | [Full MP4](../../media/residual_es_sphere_snapshot.mp4)
## Shared worm drive and recovery

The current model uses a single-start worm and 15 teeth per finger wheel. Run count_gear_teeth.py to verify all six CAD meshes. The three fingers share the same nominal angle, with small deviations from clearance and load. A 60 degree command reached 56.06, 56.04 and 56.04 degrees at the end of the opening phase. Motor parameters remain provisional. The [15-tooth corrected grid](../../results/worm_corrected_15t.json) passed 23/27 cases including two retries. Current runs use the _15t filename suffix.

### Earlier 20-tooth assumption

From tools/manipulation in the standalone environment run `python view_worm.py --shape sphere --grams 50 --offset 10 12` to see a retry. Run `python worm_trials.py` for the corrected grid or add `--baseline` to omit the in-hand position correction. Both versions use the same transmission and retry. Reports go to [baseline](../../results/worm_trials.json) and [corrected](../../results/worm_corrected.json).

Each worm rotates separately from its housing. Three independently hinged finger wheels engage opposite flanks of a shared shaft through compliant joint constraints. Each has about 5 mm total tip travel between flanks. Contact loads reflect to the shaft. The model uses a provisional single-start worm, 20 teeth, 0.035 N m motor torque, 55% torque derating, 0.003 N m shaft friction, and viscous drag based on 32 rad/s. These assumptions need measurements. Backdrive resistance is finite. Tooth sliding, wear and lead-angle-dependent locking are approximated. The 60 degree command produced about 55 degrees at the end of opening. A multi-turn input is required at this assumed ratio.

The 27 deterministic cases combine 25/50/100 g, 50 mm sphere/cube/cylinder, and XY offsets (0,0), (-8,-10), (+10,+12) mm from (85,-280) mm. Cylinder height is 50 mm. Grasp failure or loss triggers one open, retreat and reacquisition using simulator coordinates within a bounded region. The retry lowers 4 mm farther. The correction estimates in-hand XY offset at lift and compensates up to 16 mm per axis. Final checks include >40 mm lift, release, <25 mm error, 0.5 s settling and four supporting feet sampled at 50 Hz.

The original grid passed 19/27 and the correction passed 22/27 (sphere 8/9, box 5/9, cylinder 9/9). The 50 g sphere at (+10,+12) recovered. The 100 g sphere there lost grasp twice. Four boxes failed the combined placement checks. These runs used the same grid for development and evaluation. Hardware reliability and performance on unseen cases remain open.
