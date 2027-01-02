"""Known-position IK experiment with a free base and four supporting legs.

No policy training, base weld, object attachment or externally applied forces.
Contact flags are simulator measurements for this first controller prototype.
"""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import mujoco as mj
from walk_grip_env_fast import RockyWalkGrip

HERE = Path(__file__).resolve().parent

class PickPlace:
    def __init__(self, env=None):
        self.env = env if env is not None else RockyWalkGrip()
        self.m, self.d = self.env.model, self.env.data
        # Enable rolling friction for the sphere, not just sliding/torsion.
        self.m.geom('object').condim[:] = 6
        self.m.geom('object').friction[:] = [.8, .005, .001]
        self.ik = mj.MjData(self.m)
        self.reset()

    def reset(self):
        e = self.env
        e.reset(seed=4)
        e.neutral[3] = -.18
        self.d.qpos[e.q[3]] = -.18
        self.d.ctrl[3] = -.18
        self.pick = np.array([.085, -.28, .025])
        self.place = np.array([.075, -.23, .025])
        self.d.qpos[e.object_q:e.object_q+3] = self.pick
        self.m.site('place_target').pos[:] = self.place - [0, 0, .024]
        mj.mj_forward(self.m, self.d)
        self.anchors = [self.point(i, self.d)[0].copy() for i in range(5)]
        self.command = e.neutral.copy()
        self.phase = 'brace'
        self.elapsed = 0.
        self.records = []
        self.peak_tilt = 0.
        self.max_lift = 0.
        self.grasped = False
        self.finished = False
        self.reason = ''
        self.grip = 0.
        self.start_goal = self.point(1, self.d)[0].copy()
        self.goal = self.start_goal.copy()
        self.min_support = 4

    def point(self, leg, data):
        if leg == 1:
            b = data.body('Worm2')
            return b.xpos - .075*b.xmat.reshape(3,3)[:,2], b.id
        names = ['Claw1_tip', '', 'Claw3_1_tip', 'Claw4_tip', 'Claw5_tip']
        site = self.m.site(names[leg])
        return data.site(site.id).xpos.copy(), int(site.bodyid[0])

    def solve(self, leg, goal):
        e = self.env
        ids = np.arange(leg*3, leg*3+3)
        self.ik.qpos[:] = self.d.qpos
        self.ik.qpos[e.q[ids]] = self.command[ids]
        for _ in range(5):
            mj.mj_forward(self.m, self.ik)
            p, body = self.point(leg, self.ik)
            jp = np.zeros((3,self.m.nv)); jr = np.zeros_like(jp)
            mj.mj_jac(self.m, self.ik, jp, jr, p, body)
            J = jp[:,e.v[ids]]
            err = goal-p
            delta = J.T @ np.linalg.solve(J@J.T+.00001*np.eye(3),err)
            self.ik.qpos[e.q[ids]] += np.clip(delta,-.06,.06)
            for qi,n in zip(e.q[ids],np.array(e.names)[ids]):
                self.ik.qpos[qi] = np.clip(self.ik.qpos[qi],*self.m.joint(n).range)
        self.command[ids] += np.clip(self.ik.qpos[e.q[ids]]-self.command[ids],-.012,.012)

    def transition(self, name, goal=None):
        info = self.env.info()
        self.records.append({'phase':self.phase,'time':self.d.time,'tilt':info['tilt_deg'],
                             'object':info['object_position'].tolist(),'contacts':info['contacts'].tolist()})
        print(self.records[-1],flush=True)
        self.phase=name; self.elapsed=0
        self.start_goal=self.goal.copy()
        if goal is not None:self.end_goal=np.array(goal)

    def step(self):
        if self.finished:return
        e=self.env
        self.elapsed+=.02
        durations={'brace':2.,'raise':3.,'open':2.,'approach':3.,'lower':3.,'close':3.,'lift':3.,'transfer':4.,'place':3.,'release':2.,'withdraw':3.,'stow':3.,'return':3.,'stand':2.}
        duration=durations[self.phase]*0.8
        if self.phase in ['raise','approach','lower','lift','transfer','place','withdraw','stow','return']:
            a=np.clip(self.elapsed/duration,0,1); a=a*a*(3-2*a)
            self.goal=self.start_goal*(1-a)+self.end_goal*a
        target_open=1. if self.phase in ['open','approach','lower','release','withdraw'] else 0.
        self.grip+=np.clip(target_open-self.grip,-.02,.02)
        self.solve(1,self.goal)
        action=np.r_[(self.command-e.neutral)/e.scale,2*self.grip-1,-1]
        _,_,_,_,info=e.step(action)
        support=set()
        for c in self.d.contact:
            names=[self.m.geom(int(g)).name for g in c.geom]
            if 'floor' in names and c.dist<.001:
                for leg in [1,3,4,5]:
                    if any(n.startswith(f'Claw{leg}') for n in names):support.add(leg)
        if self.phase not in ['brace','return','stand']:
            self.min_support=min(self.min_support,len(support))
        self.peak_tilt=max(self.peak_tilt,info['tilt_deg'])
        self.max_lift=max(self.max_lift,float(info['object_position'][2]-.025))
        if info['tilt_deg']>20 or self.d.qpos[2]<.18:
            self.finished=True;self.reason='Stopped: balance limit';return
        if self.phase in ['lift','transfer','place'] and info['contacts'][:3].sum()<2:
            self.finished=True;self.reason='Stopped: lost grasp';return
        if self.elapsed+1e-6<duration:return
        if self.phase=='brace':self.transition('raise',self.goal+[0,0,.08])
        elif self.phase=='raise':self.transition('open')
        elif self.phase=='open':
            self.pick=info['object_position'].copy()
            self.transition('approach',self.pick+[0,0,.08])
        elif self.phase=='approach':self.transition('lower',self.pick+[0,0,.015])
        elif self.phase=='lower':self.transition('close')
        elif self.phase=='close':
            if info['contacts'][:3].sum()<2:
                self.finished=True;self.reason='Stopped: grasp not confirmed';return
            self.grasped=True;self.transition('lift',self.pick+[0,0,.07])
        elif self.phase=='lift':self.transition('transfer',self.place+[0,0,.07])
        elif self.phase=='transfer':self.transition('place',self.place+[0,0,.015])
        elif self.phase=='place':self.transition('release')
        elif self.phase=='release':self.transition('withdraw',self.place+[0,0,.08])
        elif self.phase=='withdraw':self.transition('stow',self.anchors[1]+[0,0,.10])
        elif self.phase=='stow':self.transition('return',self.anchors[1])
        elif self.phase=='return':self.transition('stand')
        elif self.phase=='stand':
            self.finished=True
            success=self.grasped and self.max_lift>.04 and np.linalg.norm(info['object_position']-self.place)<.025 and info['contacts'][:3].sum()==0
            self.reason='Success' if success else 'Placement checks failed'

    def report(self):
        return {'result':self.reason,'phase':self.phase,'peak_tilt_deg':self.peak_tilt,'minimum_supporting_legs':self.min_support,
                'max_object_lift_m':self.max_lift,'records':self.records,'final':self.env.info()['object_position'].tolist()}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--test',action='store_true');args=parser.parse_args()
    run=PickPlace()
    if args.test:
        while not run.finished:run.step()
        report=run.report();(HERE/'whole_body_result_fast.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report),flush=True)
    else:
        import mujoco.viewer
        paused=False
        def key(code):
            nonlocal paused
            if code==32:paused=not paused
            if code==82:run.reset()
        with mujoco.viewer.launch_passive(run.m,run.d,key_callback=key,show_left_ui=False,show_right_ui=False) as viewer:
            viewer.cam.lookat[:]=[0,-.12,.16];viewer.cam.distance=1.;viewer.cam.azimuth=110;viewer.cam.elevation=-30
            viewer.opt.geomgroup[:]=[1,1,0,0,0,0]
            while viewer.is_running():
                start=time.perf_counter()
                with viewer.lock():
                    if not paused:run.step()
                viewer.set_texts((None,None,f'Whole robot IK | {run.phase} | {run.reason}\nSpace pause | R restart',''))
                viewer.sync();time.sleep(max(0,.02-(time.perf_counter()-start)))

if __name__=='__main__':main()
