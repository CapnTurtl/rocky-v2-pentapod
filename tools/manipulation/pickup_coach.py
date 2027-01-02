"""Stationary safeguards, camera recovery and residual demonstration collection."""
import numpy as np
from grasp_geometry import load_estimate
from ik_guide import point

class Coach:
    def __init__(self,seed,policy=None,*,legacy=False):
        self.legacy=legacy
        self.seed=seed
        self.rng=np.random.default_rng(seed)
        self.policy=policy
        self.history=[]
        self.events=[]
        self.data=[]
        self.peak=0.
        self.best=0
        self.calls=0
        self.failed=[]
        self.balance=[]
        self.offset=0.
        self.seen=False
        self.slips=0
        self.prev=None
        self.camera=None
        self.checkpoint_calls=0
    def start(self,c,width):
        self.c=c
        self.width=width
        t=c.lab
        m=t.m
        self.limits=m.jnt_range[m.actuator_trnid[:15,0]]
        self.ids=np.r_[3:6,6:9,15:17]
        self.speed=np.r_[np.full(15,4.),2.1,2.1]
        self.prev=t.d.ctrl.copy()
        self.begin()
    def begin(self):
        self.first=len(self.data)
        self.seen=False
        self.aperture=None
        self.offset=0.
        self.timer=0
        self.balance=[]
        self.camera=None
        self.slipping=False
        self.stable=0
        self.warning=0
        self.load_centers=[]
        self.probed=False
        self.lift_reference=None
    def remember(self,skill,ok):
        self.history.append((skill,ok))
        if not ok:
            self.failed.extend((g.center.copy(),g.axis.copy()) for g in getattr(self.c,'chosen',[]))
    def filter(self,proposals):
        return [g for g in proposals if not any(np.linalg.norm(g.center-p)<.009 and
            np.dot(g.axis,v)>.94 for p,v in self.failed)]
    def command(self,ctrl,phase):
        c=self.c
        t=c.lab
        fb=t.feedback()
        pos=fb['position']
        tau=fb['effort']
        raw=ctrl.copy()
        hands=[i+13 for i in c.hand]
        opening=pos[hands]
        load=np.abs(tau[hands])
        self.timer+=1
        lifting=('Lift' in phase or 'Hold' in phase or
                 (phase.startswith('1   ') and self.timer>290 and 'Clear' not in phase))
        if not self.legacy:
            settled=(max(abs(fb["velocity"][hands]))<.04 and min(load)>.035
                     and min(opening)>.035 and max(abs(self.prev[hands]-raw[hands]))<.005)
            self.stable=self.stable+1 if lifting and settled else 0
            self.warning=max(0,self.warning-1)
            self.slipping=self.warning>0
        if lifting and min(load)>.035 and min(opening)>.035 and (self.legacy or self.stable>=6 or self.seen):
            if not self.seen:
                self.aperture=opening.copy()
                self.seen=True
            if len(hands)==2 and self.timer%8==0 and max(abs(fb['velocity'][3:9]))<.35:
                forces=np.array([load_estimate(t,i) for i in c.hand])
                if np.all(forces>.02) and forces.sum()<12:
                    # Quasi-static load center along the line joining the two hands.
                    self.load_centers.append(np.average([point(t.d,i) for i in c.hand],weights=forces,axis=0))
                    self.balance.append(float((forces[1]-forces[0])/forces.sum()))
                    if len(self.balance)>=3:
                        self.offset=np.clip(np.median(self.balance[-5:]),-.4,.4)
            if self.seen and np.any(self.aperture-opening>.025) and (self.legacy or self.stable>=6):
                self.slipping=True
                self.warning=12
                if not self.legacy:self.aperture=opening.copy()
        if lifting and self.seen and self.timer%45==0 and t.index==0 and len(hands)==1:
            import mujoco as mj
            from vision_pick import colors
            with mj.Renderer(t.m,120,160) as r:
                r.update_scene(t.d,camera="a075v_rgb",scene_option=t.opt)
                mask=colors(r.render())[0]
            cam=t.d.camera("a075v_rgb")
            v=(point(t.d,2)-cam.xpos)@cam.xmat.reshape(3,3)
            f=60/np.tan(np.radians(t.m.camera("a075v_rgb").fovy[0]/2))
            uv=v[:2]*[f,-f]/max(-v[2],.001)+[80,60]
            px=np.argwhere(mask)[:,::-1]-uv
            px=px[np.linalg.norm(px,axis=1)<20]
            if len(px)>6:
                drift=np.median(px,axis=0)
                if self.camera is None:self.camera=drift
                if np.linalg.norm(drift-self.camera)>6:
                    self.slipping=True
                    self.warning=12
                    self.events.append("visual drift")
        if lifting and self.seen and min(load)<.015:
            self.slipping=True
        if lifting and len(hands)==2 and self.offset:
            # Differential shoulder trim toward the more loaded side.
            raw[4]-=.008*self.offset
            raw[7]+=.008*self.offset
        if lifting and self.slipping:
            self.slips+=1
            raw[hands]=np.maximum(0.,raw[hands]-.03)
            # Slow the lift where finger closure already reached the hard stop.
            raw[3:9]=self.prev[3:9]+.7*(raw[3:9]-self.prev[3:9])
        ids=self.ids
        x=np.r_[1.,np.clip((self.width-.05)*20,-2,2),len(hands)==2,lifting,
            self.offset,self.slipping,t.d.body('Base_Link').xmat[6:9],
            self.prev[ids],np.clip(10*(self.prev[ids]-pos[ids]),-2,2),
            np.clip(fb['velocity'][ids],-2,2),tau[ids]]
        # Learn the next eight arm/gripper command increments, leaving stance IK intact.
        y=np.clip((raw[ids]-self.prev[ids])/.025,-1,1)
        self.data.append((x,y,raw.copy()))
        if self.policy is not None:
            delta=np.tanh(self.policy@x)
            raw[ids]+=.15*.025*(delta-y)
        raw[:15]=np.clip(raw[:15],*self.limits.T)
        raw[15:]=np.clip(raw[15:],0,np.pi/3)
        raw=self.prev+np.clip(raw-self.prev,-.02*self.speed,.02*self.speed)
        # Reduce commands pushing harder into a saturated servo. MuJoCo clips actual torque.
        cap=t.m.actuator_forcerange[:,1]
        blocked=(abs(tau)>.98*cap)&((raw-self.prev)*tau>0)
        if not self.legacy:
            # Grip torque is capped in MuJoCo; allow the commanded closure to settle.
            blocked[15:]=False
        raw[blocked]=self.prev[blocked]
        self.prev=raw.copy()
        return raw
