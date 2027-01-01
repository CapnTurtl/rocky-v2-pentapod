"""Live, repeating scripted grasp demonstration; not a learned policy."""
import time
import numpy as np
import mujoco.viewer
from bench_env import RockyGraspBench

env = RockyGraspBench(task="pick_place")
paused = False
def key(code):
    global paused
    if code == 32:
        paused = not paused

with mujoco.viewer.launch_passive(env.model, env.data, key_callback=key,
                                 show_left_ui=False, show_right_ui=False) as viewer:
    viewer.cam.lookat[:] = [.05, .02, .15]
    viewer.cam.distance = .65
    viewer.cam.azimuth = 75
    viewer.cam.elevation = -25
    viewer.opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]
    viewer.opt.sitegroup[:] = [1, 0, 0, 0, 0, 0]
    print("Live scripted pick-and-place viewer running", flush=True)
    while viewer.is_running():
        with viewer.lock():
            env.reset(seed=4)
        obj = env.data.qpos[env.object_q:env.object_q+3].copy()
        stages = [
            ('Approach', [*obj[:2], .22], 1, 60),
            ('Lower', [*obj[:2], .15], 1, 90),
            ('Grip', [*obj[:2], .15], -1, 120),
            ('Lift', [*obj[:2], .25], -1, 120),
            ('Move', [.14, .06, .25], -1, 140),
            ('Lower to target', [.14, .06, .15], -1, 120),
            ('Release', [.14, .06, .15], 1, 120),
            ('Withdraw', [.14, .06, .25], 1, 100),
        ]
        for name, goal, aperture, steps in stages:
            frame = 0
            while frame < steps and viewer.is_running():
                start = time.perf_counter()
                with viewer.lock():
                    if not paused:
                        current = np.array([0, 0, .22]) + env.command[:3]
                        action = np.r_[np.clip((np.array(goal)-current)/.002, -1, 1), aperture]
                        _, _, _, _, info = env.step(action)
                        frame += 1
                viewer.set_texts((None, None, f'Scripted grasp test | 50 g sphere | {name}\nSupported gripper | Space pauses', ''))
                viewer.sync()
                time.sleep(max(0, .02-(time.perf_counter()-start)))
            if not viewer.is_running():
                break
        print('Cycle finished', env._info(), flush=True)
env.close()
