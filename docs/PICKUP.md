# How Rocky picks things up

[Project overview](../README.md) · [Source](../tools/manipulation/) · [Pilot results](../results/pickup-pilot/report.md)

I started with a sphere at a known location. That let me test whether the robot could lift a foot, use it as a hand and stay upright on the other four legs. The harder question is what to do when the fingers close on empty space.

![Rocky grips the two yellow handles of a blue tray](../media/rocky-tray.png)

This frame comes from a saved MuJoCo demonstration. Both grippers are busy, so the other three legs support the body. The tray and handles form a free body. Contact forces keep the tray up.

## From depth to motion

1. **Find the target.** A simulated A075V-style camera supplies a 320 × 240 depth image for GraspNet. The experimental inspection view adds 58° of downward pitch to the fixed 27° mount. That view would require a movable mount or equivalent body motion on hardware.
2. **Propose a grasp.** The [GraspNet baseline](https://github.com/graspnet/graspnet-baseline) predicts parallel-jaw poses. Rocky uses their centers, widths and approach directions alongside color masks, known object heights and workcell bounds. The planner still needs these cues.
3. **Check reach.** The planner samples the finger collision meshes through 0–60° of opening. Its estimated distal opening spans about 23–175 mm. That estimate alone cannot guarantee a grip. IK checks the reach and lift targets before execution.
4. **Choose a motion.** One hand can enclose or pinch. Two hands can take separate handles or press closed grippers against opposite box faces. The original tray uses a hooking motion around its handles. Scripts use object-specific setup and fall back to IK when proposals are unsuitable.
5. **Recover.** After a miss, the controller can change its approach, shift the stance or push the object and look again. It allows three retries without resetting the scene. In one trial the cylinder moved 26 mm, rolled onto its side and stayed up for 3.98 seconds after the next pinch. Other runs failed to tip it. The 18 mm ball often passes between the closed fingertips.

The contact model uses a single-start worm and 15-tooth wheels with roughly 5 mm of fingertip play. [Mechanical tests](../results/worm_corrected_15t.json) cover a different known-position task. Motor limits, friction and compliance still need hardware measurements.

## What learned and what stayed scripted

**Pickup checkpoint 15,152** supplies small corrections to IK. Its five outputs adjust the grasp offset, lift and opening. The parallel phase logged 30,054 attempts across boxes, spheres, cylinders, compliant pads and two-hand bars. Training attempts included deliberately perturbed policies. They are a poor estimate of the final controller’s reliability.

**The imitation pilot** kept those coefficients frozen. Four successful demonstrations supplied 2,289 control steps. A second controller learned eight arm and gripper command increments from the demonstrations. Its contribution was limited to 15%. Paired perturbations then tested small policy changes against the same randomized scene. The score favors confirmed holds, clearance and time in contact, with penalties for slip warnings and large corrections.

**Safeguards** limit joint motion and servo commands, remember rejected poses within an episode and shift the camera when the target is hidden. The controller watches motor feedback and, in selected one-hand scenes, image drift. A brief two-hand test lift estimates load distribution along the line between the grippers. It cannot recover the full center of mass. The simulation uses privileged contact and height information to score attempts and trigger recovery.

**What the comparison showed.** With identical safeguards and one attempt per scene, both controllers passed 3 of 8 cases. A pass required at least 30 mm of lift with the required finger contacts for the final three seconds. The held-out seeds changed physical conditions within familiar object setups. This small comparison does not establish generalization. [See all eight outcomes](../results/pickup-pilot/report.md).

The longer experiment budgets 25 minutes for demonstrations and cloning, 85 for reward-based refinement and 10 for paired evaluation. Phase changes occur between trials. The watchdog enforces a two-hour wall-clock limit. The pilot results above are separate. Walking checkpoint 3029 remains independent.

## Run the simulation

The GraspNet experiments used MuJoCo 3.11.0, PyTorch 2.9.0 with CUDA 12.8, NumPy, Pillow and an RTX 3060 laptop GPU. Different MuJoCo versions changed the outcome of some two-hand grasps. Use a CUDA-enabled PyTorch environment. The adapter implements inference operations in PyTorch and has not been checked for numerical parity with the original CUDA extensions.

From the repository root, put the upstream code beside this checkout.

~~~bash
git clone https://github.com/graspnet/graspnet-baseline.git ../graspnet-baseline
git -C ../graspnet-baseline checkout 280c215129f759ed8649cb4e89fc5dfee55f4f80
~~~

Download the RealSense weights from the [upstream instructions and license](https://github.com/graspnet/graspnet-baseline#license) and save them as `../checkpoint-rs.tar` relative to the repository root. GraspNet’s code and weights have separate noncommercial terms. They are not bundled here.

~~~bash
cd tools/manipulation
python test_rocky_skills.py
python test_pickup_coach.py
python show_graspnet.py
python show_graspnet_trials.py 2 7 6
~~~

The first viewer shows grasp proposals. The second runs the cylinder, large box and tray. Press **C** for the camera, **Space** to pause, **R** to replay or **N** to advance in the trials viewer. Cases 0–7 are box, sphere, cylinder, pad, bar, tiny ball, tray and large box.

To try the experimental correction, run `python show_graspnet_trials.py --pilot ../../policies/pickup-pilot.npz 0 6 7`. To start a fresh bounded experiment, run `python pickup_two_hours.py`. It writes into a timestamped local folder under `pickup_pilots/`. Keep the computer awake. The default viewer retains the original pickup controller.
