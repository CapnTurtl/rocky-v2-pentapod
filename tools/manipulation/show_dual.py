import time
import mujoco.viewer
from dual_test import Lab,Dual
import sys
from tip_test import Tip
tip='--tip' in sys.argv
t=Lab(knobs=not tip,tip=tip)
c=Tip(t) if tip else Dual(t)
c.peak=0
initial=t.d.qpos.copy(),t.d.ctrl.copy(),c.ref.copy()
keys=[]
k=0
paused=False
with mujoco.viewer.launch_passive(t.m,t.d,key_callback=keys.append,show_left_ui=False,show_right_ui=False) as v:
    v.cam.azimuth=53
    v.cam.elevation=-22
    v.cam.distance=1.0
    v.cam.lookat[:]=[-.105,-.136,.155]
    v.opt.geomgroup[:]=t.opt.geomgroup
    v.opt.sitegroup[:]=0
    while v.is_running():
        now=time.perf_counter()
        with v.lock():
            while keys:
                code=keys.pop()
                if code==32:paused=not paused
                if code==67:
                    v.cam.type=0 if v.cam.type==2 else 2
                    v.cam.fixedcamid=t.m.camera('a075v_rgb').id
                if code==82:k=1050
            if k>=1050:
                t.reset()
                t.d.qpos[:],t.d.ctrl[:],c.ref[:]=initial
                c.control[:]=initial[1]
                c.verified=False
                c.peak=0
                k=0
            if not paused:
                c.step(k)
                k+=1
        phase=next(label for end,label in [(180,'Reach'),(290,'Grip'),(490,'Lift'),(615,'Shift'),(745,'Lower'),(840,'Release'),(1100,'Withdraw')] if k<end)
        if tip:
            phase=next(label for end,label in [(140,'Reach'),(260,'Tip'),(335,'Withdraw'),(415,'Observe'),(550,'Regrasp'),(670,'Close'),(1100,'Lift')] if k<end)
            if k>670:c.peak=max(c.peak,t.d.xpos[t.obj,2]-.017)
        title='Block' if tip else 'Two hands'
        v.set_texts((None,None,f'{title}  |  {phase}  |  Peak lift {c.peak*1000:.0f} mm\nC  Onboard RGB / external     Space  Pause     R  Replay',''))
        v.sync()
        time.sleep(max(0,.02-time.perf_counter()+now))
