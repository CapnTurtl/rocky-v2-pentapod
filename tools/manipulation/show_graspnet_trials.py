import time
from pathlib import Path
import numpy as np
import mujoco.viewer

import argparse,hashlib
from pickup_coach import Coach
parser=argparse.ArgumentParser()
parser.add_argument('cases',type=int,nargs='*')
parser.add_argument('--pilot',type=Path)
parser.add_argument('--seed',type=int,default=10100)
args=parser.parse_args()
path=Path('pickup_runs/20270102_032304/latest.npz')
with np.load(path) as f:
    w=f['weights']
    assert int(f['pair'])==15152
if args.pilot:
    with np.load(args.pilot) as snapshot:
        assert snapshot['parent_sha256'].item()==hashlib.sha256(path.read_bytes()).hexdigest()
        assert np.array_equal(snapshot['parent'],w)
        residual=snapshot['policy']
        assert residual.shape==(8,41) and np.isfinite(residual).all()

from rocky_graspnet import Baseline

base=Path(__file__).resolve().parents[3]
engine=Baseline(base/"graspnet-baseline",base/"checkpoint-rs.tar")
from grasp_recovery import run
import sys
for case in args.cases or range(8):
    if not 0<=case<=7:raise ValueError("Object case must be 0 to 7")
    coach=None
    if args.pilot:
        coach=Coach(args.seed+case,residual)
        coach.parent=w
    n,t,name,g,frames,result,skills=run(50000+case,engine,w,coach)
    if not frames:continue
    keys=[]
    with mujoco.viewer.launch_passive(t.m,t.d,key_callback=keys.append,show_left_ui=False,show_right_ui=False) as v:
        v.opt.geomgroup[:]=t.opt.geomgroup
        v.opt.sitegroup[:]=0
        v.cam.lookat[:]=[-.105,-.136,.15] if name in ('bar','tray','large box') else [.02,-.22,.14]
        v.cam.distance=.99 if name in ('bar','tray','large box') else .70
        v.cam.azimuth=53 if name in ('bar','tray','large box') else 110
        v.cam.elevation=-21
        i=0
        paused=False
        while i<len(frames)+100:
            if not v.is_running():raise SystemExit
            start=time.perf_counter()
            with v.lock():
                while keys:
                    key=keys.pop()
                    if key==32:paused=not paused
                    if key==82:i=0;paused=False
                    if key==78:i=len(frames)+100;paused=False
                    if key==67:
                        v.cam.type=0 if v.cam.type==2 else 2
                        v.cam.fixedcamid=t.m.camera('a075v_rgb').id
                t.d.qpos[:],t.d.ctrl[:],t.d.time,z,status,held=frames[min(i,len(frames)-1)]
                mujoco.mj_forward(t.m,t.d)
            if i>=len(frames):status='Held' if result[1] else 'Missed'
            v.set_texts((None,None,f'Rocky   |   {held/50:.1f}s held    {name.title()}   {g:.0f} g    |    {status}    {z*1000:.0f} mm\nSpace  Pause     R  Replay     N  Next     C  Camera',''))
            v.sync()
            if not paused:i+=1
            time.sleep(max(0,.02-time.perf_counter()+start))
