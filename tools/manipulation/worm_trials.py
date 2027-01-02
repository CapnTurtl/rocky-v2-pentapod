"""Run from tools/manipulation with the standalone gripper environment."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from dataclasses import asdict
from pathlib import Path
import json
import sys
import numpy as np
import mujoco as mj
from whole_body_pick_place_fast import PickPlace
from walk_grip_env_rl import RockyWalkGrip
from worm_drive import WormDrive


class Trial(PickPlace):
    def __init__(self, shape, grams, dx, dy, drive=WormDrive(), camera=False):
        self.offset = np.array([dx, dy, 0]) / 1000
        super().__init__(RockyWalkGrip(shape, drive=drive, mass=grams/1000, camera=camera))

    def reset(self):
        super().reset()
        self.pick += self.offset
        self.d.qpos[self.env.object_q:self.env.object_q+3] = self.pick
        mj.mj_forward(self.m, self.d)
        self.retry = 0
        self.failure = ''
        self.stable = 0

    def step(self):
        if self.finished:
            return
        if self.phase == 'recover':
            self.elapsed += .02
            self.grip = min(1., self.grip+.02)
            self.goal = self.start_goal + np.clip((self.elapsed-1)/2,0,1)*(self.end_goal-self.start_goal)
            self.solve(1, self.goal)
            e = self.env
            info = e.step(np.r_[(self.command-e.neutral)/e.scale,2*self.grip-1,-1])[4]
            self.peak_tilt = max(self.peak_tilt, info['tilt_deg'])
            if info['tilt_deg'] > 20 or self.d.qpos[2] < .18:
                self.finished, self.reason = True, 'Stopped: balance limit'
            elif self.elapsed >= 3:
                obj = info['object_position']
                if np.linalg.norm(obj[:2]-self.anchors[1][:2]) > .135 or abs(obj[2]-.025)>.012:
                    self.finished, self.reason = True, 'Outside retry region'
                else:
                    self.pick = obj.copy()
                    self.transition('approach', self.pick+[0,0,.08])
        else:
            super().step()
        if not np.isfinite(self.d.qpos).all() or any(w.number for w in self.d.warning):
            self.finished, self.reason = True, 'Physics warning'
            return
        grounded = set()
        for c in self.d.contact:
            names = [self.m.geom(int(g)).name for g in c.geom]
            if 'floor' in names and c.efc_address >= 0 and self.d.efc_force[c.efc_address] > .01:
                grounded.update(i for i in (1,3,4,5) if any(n.startswith(f'Claw{i}') for n in names))
        if self.phase not in ('brace','stand'):
            self.min_support = min(self.min_support,len(grounded))
        e = self.env
        speed = np.linalg.norm(self.d.qvel[e.object_v:e.object_v+3])
        near = np.linalg.norm(e.info()['object_position']-self.place)<.025
        self.stable = self.stable+1 if near and speed<.01 and not e.contacts.any() else 0
        if self.reason in ('Stopped: grasp not confirmed','Stopped: lost grasp') and not self.retry:
            self.failure = self.reason
            self.retry = 1
            self.finished, self.reason, self.grasped = False, '', False
            self.max_lift = 0
            self.transition('recover', self.goal+[0,0,.065])
        if self.reason == 'Success' and (self.stable<25 or self.min_support<4):
            self.reason = 'Support or settling check failed'

    def transition(self, name, goal=None):
        # Estimate displacement within the grasp at the top of the lift.
        if name == 'transfer':
            measured = self.env.info()['object_position']
            self.correction = np.clip(self.goal-measured, -.016, .016)
            self.correction[2] = 0
        if name in ('transfer', 'place', 'withdraw') and '--baseline' not in sys.argv:
            goal = goal + self.correction
        if self.retry and name=='lower':
            goal = self.pick+[0,0,.011]
        super().transition(name,goal)


def evaluate(case):
    shape, grams, dx, dy = case
    run = Trial(*case)
    while not run.finished:
        run.step()
    error = np.linalg.norm(run.env.info()['object_position']-run.place)
    return dict(shape=shape, grams=grams, offset_mm=[dx,dy], result=run.reason,
                retry=run.retry, first_failure=run.failure, tilt_deg=run.peak_tilt,
                supporting_legs=run.min_support, lift_mm=1000*run.max_lift,
                error_mm=1000*error, seconds=run.d.time)


if __name__ == '__main__':
    cases = [(s,g,x,y) for s,g,(x,y) in product(
        ('sphere','box','cylinder'), (25,50,100), ((0,0),(-8,-10),(10,12)))]
    path = Path(__file__).resolve().parents[2]/'results/worm_corrected_15t.json'
    if '--baseline' in sys.argv:
        path = path.with_name('worm_trials_15t.json')
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(evaluate,cases):
            rows.append(row)
            path.write_text(json.dumps(dict(drive=asdict(WormDrive()), trials=rows),indent=2))
            print(len(rows),row,flush=True)
