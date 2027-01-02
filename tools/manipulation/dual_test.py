import numpy as np
import mujoco as mj
from transport_lab import Lab,xyz
from guided_transport import Controller
from ik_guide import point

from grasp_geometry import knobs, inspection_pitch, load_estimate
class Dual(Controller):
    def __init__(self,t,handles=True):
        self.lab=t
        self.sim=mj.MjData(t.m)
        self.hand=[2,3]
        self.phase='Lift'
        t.index=5
        t.reset()
        m,d,e=t.m,t.d,t.robot
        self.ref=e.neutral.copy()
        self.ref[[0,9]]=[-.78,.52]
        self.ref[[4,7]]+=.76
        self.ref[[5,8]]-=.76
        d.qpos[e.q]=self.ref
        self.control=np.r_[self.ref,.9,.9]
        d.ctrl[:]=self.control
        for i in (2,3):
            d.joint(f'shaft{i}').qpos[0]=13.5
        d.qpos[e.finger_q]=.9
        d.joint('prop5_free').qpos[:3]=xyz(.012,.21,.018)
        mj.mj_forward(m,d)
        feet={i:self.tip(i,d)+xyz(0,.068) for i in (1,4,5)}
        d.qpos[2]=.26
        mj.mju_axisAngle2Quat(d.qpos[3:7],np.array([-.8,.6,0.]),.18)
        feet[5]=np.array([.145,.245,0.])
        for _ in range(65):self.solve(feet)
        d.qpos[e.q]=self.ref
        d.ctrl[:15]=self.ref
        mj.mj_forward(m,d)
        print("feet",[self.tip(i,d) for i in feet],self.ref)
        self.start={i:point(d,i) for i in self.hand}
        inspection_pitch(t)
        if handles:
            with mj.Renderer(m,480,640) as sensor:self.pick=knobs(t,sensor)
        self.shift=xyz(0,.032)
        self.verified=False
        self.peak=0.
        for zone in ("pick","drop"):
            for side in (-1,1):
                for axis in ("x","y"):
                    m.geom(zone+str(side)+axis).rgba[3]=0
    def step(self,k):
        t=self.lab
        u=np.clip((k-30)/145,0,1)
        v=np.clip((k-290)/120,0,1)
        v-=np.clip((k-615)/120,0,1)
        shift=self.shift*np.clip((k-490)/120,0,1)
        self.control[15:]=.90*(np.clip((265-k)/85,0,1)+np.clip((k-745)/80,0,1))
        v+=np.clip((k-840)/100,0,1)
        self.solve({i:(1-u)*self.start[i]+u*(self.pick[i]+shift+[0,0,.012+.055*v]) for i in self.hand})
        t.advance(self.control)
        self.verified |= t.lifted
        self.peak=max(self.peak,t.d.xpos[t.obj,2]-.018)
        if k==490 and t.lifted:
            forces=np.array([load_estimate(t,i) for i in self.hand])
            if np.all(forces>0):
                self.balance=np.average([self.pick[i][:2] for i in self.hand],axis=0,weights=forces)
                print("Estimated balance along bar, mm from midpoint",202*(forces[1]-forces[0])/forces.sum())
        if k%50==0:
            print(k,t.d.qpos[:3].round(3),round(t.robot.info()['tilt_deg'],2),t.d.xpos[t.obj].round(3),t.feedback()['position'][-2:].round(2),[point(t.d,i).round(3) for i in self.hand])
if __name__=='__main__':
    c=Dual(Lab(knobs=True))
    for k in range(1001):c.step(k)
