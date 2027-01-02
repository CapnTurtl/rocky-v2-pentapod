"""Contact-based stationary IK skills. All distances in metres."""
import numpy as np
import mujoco as mj
from dual_test import Dual,Lab,point
from tip_test import Tip
from transport_lab import xyz,RIGHT,FORWARD

UP=np.array([0.,0.,1.])
class Motion:
    def __init__(self,c):
        self.c=c
        self.t=c.lab
        self.frames=[]
        self.good=self.peak=0
        self.verbose=True
    def move(self,label,goals,opening,steps):
        t,c=self.t,self.c
        d=t.d
        start={i:point(d,i).copy() for i in goals}
        grip=c.control[15:].copy()
        for k in range(1,steps+1):
            a=k/steps
            a=a*a*(3-2*a)
            targets={i:start[i]*(1-a)+p*a for i,p in goals.items()}
            if hasattr(c,'coach') and label in ('Lift','Hold','Pinch','Enclose','Hook and support','Squeeze'):
                fb=t.feedback()
                for i in c.hand:
                    j=i+13
                    u=np.array([1,(c.coach.width-.05)*40,len(c.hand)==2,label in ('Lift','Hold'),
                                fb['position'][j],abs(fb['effort'][j]),np.radians(t.robot.info()['tilt_deg'])*5])
                    corr=np.tanh(c.coach.parent@u.clip(-2,2))
                    c.coach.checkpoint_calls+=1
                    targets[i]+=.0015*corr[:3]*a
            c.solve(targets)
            c.control[15:]=grip*(1-a)+np.broadcast_to(opening,(2,))*a
            t.advance(c.control)
            z=d.xpos[t.obj,2]-t.origin[2]
            fingers=list(map(len,t.finger_contacts))
            contact=min(fingers)>=1 if len(goals)==2 else fingers[0]>=2
            self.good=self.good+1 if contact and z>=.03 and not t.on_floor else 0
            self.peak=max(self.peak,z)
            self.frames.append((d.qpos.copy(),d.time,label,z,self.good))
        if self.verbose and label=="Hold":
            for con in d.contact:
                if t.obj in t.m.geom_bodyid[con.geom]:
                    print([t.m.geom(i).name for i in con.geom],con.pos.round(3),con.frame[:3].round(2))
        if self.verbose:print(label, np.round(d.xpos[t.obj]*1000), fingers, self.good, [np.round(point(d,i)*1000) for i in goals],flush=True)

def paired(w=.165,h=.048,pressure=.017,mode='squeeze'):
    t=Lab(prop=('ledge' if mode=='scoop' else 'box',[w,.014 if mode=="scoop" else .034,h],95))
    c=Dual(t,handles=False)
    d=t.d
    d.joint('prop5_free').qpos[:3]=xyz(0,1.44,.018)
    t.index=0
    t.name='object'
    t.obj=t.m.body('object').id
    t.origin=xyz(.012,.21,h)
    d.joint('object_free').qpos[:3]=t.origin
    mj.mj_forward(t.m,d)
    a=Motion(c)
    def pair(radius,z):
        return {i:xyz(.012+s*radius,.21+(.014 if mode=="scoop" and i==2 else 0),z) for i,s in [(2,-1),(3,1)]}
    if mode=='scoop':
        a.move('Open',pair(w+pressure,.154),.84,85)
        a.move('Lower around rim',pair(w+pressure,2*h+.011),.84,110)
        a.move('Hook under',pair(w+pressure,2*h+.011),0.,95)
        for label,z,k in [('Lift',.08,110),('Hold',.08,160)]:
            a.move(label,pair(w+pressure,2*h+z),0.,k)
        return a
    a.move('Close',pair(w+.062,.155),0.,80)
    a.move('Flank',pair(w+.062,h),0.,120)
    a.move('Squeeze',pair(w+pressure,h),0.,90)
    a.move('Lift',pair(w+pressure,h+.062),0.,120)
    a.move('Hold',pair(w+pressure,h+.062),0.,155)
    return a


def single_motion(a,p,scoop=False):
    grip=[.84 if scoop else .35,0]
    a.move('Align',{2:p+.09*UP},grip,120)
    a.move('Lower',{2:p},grip,120)
    a.move('Sweep under rim' if scoop else 'Pinch',{2:p},0.,80)
    a.move('Lift',{2:p+.062*UP},0.,110)
    a.move('Hold',{2:p+.062*UP},0.,155)
    return a

def single(radius=.016,scoop=False):
    t=Lab(prop=('flange',[radius,.025],45) if scoop else ('sphere',[radius],15))
    c=Tip(t)
    t.origin=np.array([.044,-.28,.025 if scoop else radius])
    t.d.joint('object_free').qpos[:3]=t.origin
    mj.mj_forward(t.m,t.d)
    p=c.locate(.056 if scoop else radius)+UP*(.006 if scoop else .019)
    return single_motion(Motion(c),p,scoop)

def retry(c,width):
    """One fresh observation and different grip after an empty one-hand lift."""
    t=c.lab
    fb=t.feedback()
    if c.hand!=[2] or t.index!=0 or t.robot.info()['tilt_deg']>15:return None
    if fb['position'][15]>.05 or abs(fb['effort'][15])>.065:return None
    a=Motion(c)
    a.move('Clear view',{2:c.start[2]},0.,115)
    try:
        target=Tip.locate(c,c.pick[2][2])
    except ValueError:
        return None
    if not np.isfinite(target).all() or np.linalg.norm(target[:2]-c.pick[2][:2])>.06:return None
    return single_motion(a,target+np.array([0.,-.010,.012]))

if __name__=='__main__':
    import sys
    cases={'pinch':single,'tiny':lambda:single(.009),'squeeze':paired,
           'scoop':lambda:single(.030,True),'rim':lambda:paired(.215,.037,-.010,'scoop')}
    for name in sys.argv[1:] or cases:
        a=cases[name]()
        print(name,'peak',a.peak,'hold',a.good/50)
