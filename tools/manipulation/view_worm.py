"""Live replay of a selected test case with the shared shaft model."""
import argparse
import time
import mujoco.viewer
from worm_trials import Trial

parser = argparse.ArgumentParser()
parser.add_argument('--shape', choices=['sphere', 'box', 'cylinder'], default='sphere')
parser.add_argument('--grams', type=int, choices=[25, 50, 100], default=50)
parser.add_argument('--offset', nargs=2, type=float, default=[0, 0], metavar=('X_MM', 'Y_MM'))
args = parser.parse_args()
run = Trial(args.shape, args.grams, *args.offset)
paused = False
restart = False


def key(code):
    global paused, restart
    if code == 32:
        paused = not paused
    if code == 82:
        restart = True


with mujoco.viewer.launch_passive(run.m, run.d, key_callback=key,
                                 show_left_ui=False, show_right_ui=False) as viewer:
    viewer.cam.lookat[:] = [.04, -.19, .13]
    viewer.cam.distance = .91
    viewer.cam.azimuth = 105
    viewer.cam.elevation = -28
    viewer.opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]
    while viewer.is_running():
        start = time.perf_counter()
        with viewer.lock():
            if restart:
                run.reset()
                restart = False
            if not paused:
                run.step()
            turns = run.d.joint('shaft2').qpos[0] / 6.283185307
        viewer.set_texts((None, None,
            f'{args.shape}  {args.grams} g  |  {run.phase}  |  {run.reason}\n'
            f'Worm turns {turns:.2f}  |  Retry {run.retry}  |  Space pause  R reset', ''))
        viewer.sync()
        time.sleep(max(0, .02 - (time.perf_counter()-start)))
