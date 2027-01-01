# Rocky grasping experiments

Terrain training was confirmed to be advancing before these experiments began. These prototypes run on the CPU and do not update the walking policy.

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

This is a native MuJoCo prototype with reset/step methods. It has not yet been registered as a batched mjlab training task. Its simple manipulation rewards will need tuning. No manipulation training is running.

## Next training stages

1. Train grasp, lift and release on the supported rig with varied object positions and sizes.
2. Train the robot to stop and support itself on the other limbs while one gripper reaches. Score support, tilt and unwanted contact alongside grasp success.
3. Combine the walking actor with a controller that selects approach, brace, grasp, lift, carry and place. Continue using closed grippers during ordinary walking.
4. Test carrying before adding uneven terrain. Verify that the released object stays at the target and that all five limbs can return to walking.

The terrain run finished separately at checkpoint 3029. Its model retains closed, rigid grippers so this first terrain adaptation stays compatible with the earlier five-surface baseline. The manipulation prototypes include the articulated fingers and backlash.

## Running the checks

Use the mjlab installation and overlay described in the main README. From the repository root:

```bash
uv run --project ../mjlab-rocky python tools/manipulation/view_pick_place.py
uv run --project ../mjlab-rocky python tools/manipulation/test_pick_place.py
uv run --project ../mjlab-rocky python tools/manipulation/walk_grip_env.py
```

The viewer repeats the scripted sequence at a target 1x simulation speed; Space pauses it. Actual rendering speed depends on the computer. The whole-robot smoke test uses the bundled checkpoint 770. Meshes are located through the installed mjlab package.
