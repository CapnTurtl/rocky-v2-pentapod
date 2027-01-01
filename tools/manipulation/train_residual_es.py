"""Experimental ES-trained residual policy on the faster IK controller.
Three simulated shapes; known poses and scripted phases. Not a standalone policy.
"""
import argparse
import contextlib
import os
from pathlib import Path
import numpy as np
from whole_body_pick_place_rl import PickPlace

SHAPES = ('sphere', 'box', 'cylinder')
PHASES = ('brace', 'raise', 'open', 'approach', 'lower', 'close', 'lift', 'transfer', 'place', 'release', 'withdraw', 'stow', 'return', 'stand')
OUT = Path(__file__).resolve().parents[2] / 'policies' / 'gripper_residual_es.npz'

def features(run, shape_index):
    obj = run.env.info()['object_position']
    v = np.r_[1.0, np.eye(len(PHASES))[PHASES.index(run.phase)], np.eye(3)[shape_index], (obj-run.pick)/.1, (run.place-obj)/.1, run.grip, run.peak_tilt/20]
    return np.clip(v, -3, 3)

def episode(run, shape_index, weights):
    run.reset()
    original_step = run.env.step
    def apply(base):
        delta = np.tanh(weights @ features(run, shape_index))
        action = base.copy()
        action[3:6] += .10 * delta[:3]
        action[15] = np.clip(action[15] + .2 * delta[3], -1, 1)
        return original_step(action)
    run.env.step = apply
    try:
        with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
            for _ in range(1700):
                if run.finished:
                    break
                run.step()
    finally:
        run.env.step = original_step
    obj = run.env.info()['object_position']
    error = float(np.linalg.norm(obj - run.place))
    success = run.reason == 'Success'
    score = 3*run.grasped + 4*np.clip(run.max_lift/.05, 0, 1) + 4*np.exp(-error/.05) + 10*success - .05*run.peak_tilt - 2*(run.min_support < 4)
    return float(score), run.reason or 'timeout', error, run.max_lift, run.peak_tilt, run.min_support

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs', type=int, default=1000)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    runs = [PickPlace(s) for s in SHAPES]
    weights = np.zeros((4, len(features(runs[0], 0))))
    start = 0
    if args.resume and OUT.exists():
        saved = np.load(OUT)
        weights = saved['weights']
        start = int(saved['pair']) + 1
    sigma = .1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for pair in range(start, start + args.pairs):
        idx = pair % len(SHAPES)
        noise = np.random.default_rng(4222 + pair).normal(size=weights.shape)
        plus = episode(runs[idx], idx, weights + sigma*noise)
        print('pair', pair, SHAPES[idx], '+', plus, flush=True)
        minus = episode(runs[idx], idx, weights - sigma*noise)
        print('pair', pair, SHAPES[idx], '-', minus, flush=True)
        diff = np.clip((plus[0] - minus[0]) / 10.0, -1, 1)
        weights = np.clip(weights + .002 * diff * noise / (2*sigma), -.5, .5)
        np.savez(OUT, weights=weights, pair=pair, shapes=SHAPES, phases=PHASES, sigma=sigma)
        print('update', pair, 'delta', diff, 'checkpoint', OUT, flush=True)

if __name__ == '__main__':
   main()
