"""Stationary GraspNet + IK recovery on the existing Rocky workcell.
Only setup changes qpos. The simulator judges hold duration; retries use images.
"""
import numpy as np
import mujoco as mj
from pickup_session import scene,trial
from contact_skills import Motion,UP,Dual,Lab,point
from transport_lab import RIGHT,FORWARD,xyz,HEIGHT,RACK
from vision_pick import rays,colors
from rocky_skills import detect,plan,openings,strategies

def setup(n):
    if n<50005:return scene(n)
    if n==50005:
        c,_,_,_=scene(50000)
        t=c.lab
        # Park the training prop and activate the original 18 mm ball.
        t.d.joint('object_free').qpos[:3]=xyz(*RACK[0],t.origin[2])
        idx=3
        center=np.array([.044,-.28,.009])
    else:
        big=n==50007
        t=Lab(prop=('box',[.165,.034,.048],95) if big else None)
        c=Dual(t,handles=False)
        t.d.joint('prop5_free').qpos[:3]=xyz(*RACK[5],HEIGHT[5])
        idx=0 if big else 4
        center=xyz(.012,.21,.048 if big else HEIGHT[4])
        c.pick={i:center+s*.202*RIGHT+(.0 if big else .04)*UP for i,s in [(2,-1),(3,1)]}
    t.index=idx
    t.name=f'prop{idx}' if idx else 'object'
    t.obj=t.m.body(t.name).id
    t.origin=center
    t.d.joint(t.name+'_free').qpos[:3]=center
    mj.mj_forward(t.m,t.d)
    if idx==3:
        c.pick={2:center.copy()}
        return c,'tiny ball',.018,6
    return (c,'large box',.330,95) if idx==0 else (c,'tray',.036,140)

def observe(c):
    t=c.lab
    with mj.Renderer(t.m,240,320) as sensor:
        rgb=t.observe(sensor)['rgb']
    r,g,b=rgb.astype(float).transpose(2,0,1)
    mask=colors(rgb)[t.index]
    if t.index==0:mask=(r>100)&(g<.59*r)&(b<.32*r)
    if t.index==3:mask=(r>130)&(g>.60*r)&(b<.22*r)
    if t.index>=3:mask &= (g>.48*r)&(b<.31*r)
    px=np.argwhere(mask)
    if not len(px):return None
    o,v=rays(t,'a075v_rgb',px,mask.shape)
    if t.index==0 and len(c.hand)==2:
        # Refit the long axis from the box silhouette after it moves.
        pts=o+v*((.096-o[2])/np.minimum(-1e-6,v[:,2:3]))
        pts=pts[np.linalg.norm(pts-xyz(.012,.21,.096),axis=1)<.23]
        if len(pts)<20:return None
        direction=np.linalg.eigh(np.cov(pts[:,:2].T))[1][:,-1]
        axis=np.r_[direction,0.]
        if axis@RIGHT<0:axis=-axis
        normal=np.cross(UP,axis)
        center=sum(vec*np.mean(np.percentile(pts@vec,[1,99])) for vec in (axis,normal))+.048*UP
        return {2:center-.202*axis,3:center+.202*axis}
    found={}
    for i,p in c.pick.items():
        hits=o+v*((p[2]-o[2])/np.minimum(-1e-6,v[:,2:3]))
        hits=hits[np.linalg.norm(hits-p,axis=1)<.085]
        if len(hits)<4:return None
        found[i]=np.mean(np.percentile(hits,[2,98],axis=0),axis=0)
    return found

def shift(a,delta):
    # Move the chassis relative to the planted support feet.
    c=a.c
    t=c.lab
    feet={i:c.tip(i,t.d)-delta for i in range(1,6) if i not in c.hand}
    ref=c.ref.copy()
    for _ in range(32):c.solve(feet)
    goal=c.ref.copy()
    c.ref[:]=ref
    for k in range(1,51):
        c.ref[:]=ref+(goal-ref)*(k/50)
        c.control[:15]=c.ref
        t.advance(c.control)

def reposition(a,p,width,cylinder):
    # Off-centre lateral sweep. A physical tip is possible, never assumed.
    side=1 if p[0]<.046 else -1
    start=p.copy()
    start[0]-=side*(width/2+.033)
    start[2]=max(.033,p[2]*(1.8 if cylinder else 1.1)+.008)
    a.move('Prepare sweep',{2:start+.055*UP},0,65)
    a.move('Approach side',{2:start},0,70)
    end=start+np.array([side*(width/2+.036),.006,0.])
    a.move('Roll or tip',{2:end},0,85)
    a.move('Withdraw',{2:end+.075*UP},0,65)
    a.move('Clear view',a.c.start,0,80)

def pick_one(a,p,width,attempt,axis):
    # Vary the approach path without requesting a fictitious wrist DOF.
    pinch=attempt in (1,3) or width<.028
    spread=[.38 if pinch else .85,0.]
    z=[.019,.007,.014,.010][attempt]
    low=p+np.array([0.,[-.006,-.016,-.010,-.013][attempt],z])
    offset=-axis[:2]*.045+np.array([.012*(-1)**attempt,.004])
    pre=low+np.r_[offset,.085]
    a.move('Angle approach',{2:pre},spread,100)
    a.move('Descend',{2:low},spread,115)
    a.move('Pinch' if pinch else 'Enclose',{2:low},0,90)
    a.move('Lift',{2:low+.062*UP},0,120)
    a.move('Hold',{2:low+.062*UP},0,155)

def pair_motion(a,picks,skill,j):
    center=np.mean(list(picks.values()),axis=0)
    axis=picks[3]-picks[2]
    axis[2]=0
    axis/=np.linalg.norm(axis)
    def pair(r,z):
        return {i:center+s*r*axis+(z-center[2])*UP for i,s in [(2,-1),(3,1)]}
    if skill=='closed-hand squeeze':
        r=.165+[.012,.017,.020,.015][j]
        a.move('Close',pair(.227,.155),0,80)
        a.move('Flank',pair(.227,.048),0,120)
        a.move('Squeeze',pair(r,.048),0,90)
        high=pair(r,.110)
    else:
        # Curl under the existing bar/around the original tray handles.
        low={i:p+UP*[.012,.005,.017,.009][j] for i,p in picks.items()}
        a.move('Spread',{i:p+.083*UP for i,p in low.items()},.91,95)
        a.move('Straddle',low,.91,110)
        a.move('Hook and support',low,0,90)
        high={i:p+.061*UP for i,p in low.items()}
    a.move('Lift',high,0,120)
    a.move('Hold',high,0,155)


def randomize(c,rng):
    t=c.lab
    m,d=t.m,t.d
    q=d.qpos.copy()
    v=d.qvel.copy()
    ctrl=d.ctrl.copy()
    mask=m.body_rootid==t.obj
    factor=rng.uniform(.82,1.18)
    m.body_mass[mask]*=factor
    m.body_inertia[mask]*=factor
    m.geom_friction[mask[m.geom_bodyid],0]*=rng.uniform(.83,1.15)
    m.actuator_forcerange[:]*=rng.uniform(.92,1.,(17,1))
    m.tendon_range[:]*=rng.uniform(.9,1.1,(6,1))
    mj.mj_setConst(m,d)
    d.qpos[:],d.qvel[:],d.ctrl[:]=q,v,ctrl
    delta=rng.uniform(-.003,.003,2)
    d.joint(t.name+'_free').qpos[:2]+=delta
    for p in c.pick.values():
        p[:2]+=(delta if c.coach.legacy else 0)+rng.normal(0,.001,2)
    mj.mj_forward(m,d)

def run(n,engine,w,coach=None,retries=3):
    if n<50005 and hasattr(coach,"scene_seed"):
        c,name,width,grams=scene(5*coach.scene_seed+n%5)
    else:
        c,name,width,grams=setup(n)
    if coach is not None:
        c.coach=coach
        coach.start(c,width)
        randomize(c,coach.rng)
    t=c.lab
    a=Motion(c)
    a.verbose=False
    frames=[]
    phase=['Observe']
    advance=t.advance
    move=a.move
    good=0
    def record(ctrl):
        nonlocal good
        if coach is not None and not coach.legacy and not coach.probed and len(c.hand)==2:
            # Pause at the beginning of the lift, using only kinematic hand height.
            lifting="Lift" in phase[0] or (phase[0].endswith("paired handles") and coach.timer>290)
            z=np.mean([point(t.d,i)[2] for i in c.hand])
            if lifting and coach.lift_reference is None:coach.lift_reference=z
            if lifting and z-coach.lift_reference>.012:
                coach.probed=True
                coach.events.append("load probe")
                for _ in range(12):record(ctrl)
        advance(coach.command(ctrl,phase[0]) if coach is not None else ctrl)
        h=t.d.xpos[t.obj,2]-t.origin[2]
        contacts=list(map(len,t.finger_contacts))
        held=contacts[0]>=2 if len(c.hand)==1 else min(contacts)>0
        if t.index>=4:held=held and t.hold>0
        good=good+1 if held and not t.on_floor and h>=.03 else 0
        if coach is not None:
            coach.peak=max(coach.peak,float(h))
            coach.best=max(coach.best,good)
        frames.append((t.d.qpos.copy(),t.d.ctrl.copy(),t.d.time,h,phase[0],good))
    def label(s,*args):
        phase[0]=f'{j+1}   {s}'
        move(s,*args)
    t.advance=record
    a.move=label
    anchors={i:p.copy() for i,p in c.pick.items()}
    attempts=[]
    table=openings(t)
    for j in range(min(3,retries)+1):
        good=0
        if j:
            if t.robot.info()['tilt_deg']>15:break
            fb=t.feedback()
            if any(fb['position'][i+13]>.05 and abs(fb['effort'][i+13])>.065 for i in c.hand):
                a.move('Set down before retry',{i:point(t.d,i)-.048*UP for i in c.hand},0.,65)
            # Release before retreating; never reset the prop or robot.
            a.move('Release',{i:point(t.d,i) for i in c.hand},.8,55)
            a.move('Clear view',c.start,0 if len(c.hand)==1 else .9,100)
            if j==2:
                phase[0]='Reposition stance'
                shift(a,np.array([.008,-.006,0]))
            if j==3 and len(c.hand)==1:
                fresh=observe(c)
                if fresh is None:break
                before=t.d.xpos[t.obj].copy()
                reposition(a,fresh[2],width,name=='cylinder')
                print(name,'sweep displacement mm',round(np.linalg.norm(t.d.xpos[t.obj]-before)*1000,1),'axis z',round(t.d.xmat[t.obj,8],2),flush=True)
        if j or n in (50005,50006) or (coach is not None and not coach.legacy and n<50004):
            fresh=observe(c)
            if fresh is None and coach is not None:
                phase[0]="Active view"
                shift(a,np.array([-.006,.008,0]))
                coach.events.append("camera shift")
                fresh=observe(c)
            if fresh is None:
                print(name,'occluded',j,flush=True)
                continue
            anchors=fresh
        c.pick={i:p.copy() for i,p in anchors.items()}
        props=detect(t,engine)
        if coach is not None:
            coach.begin()
            props=coach.filter(props)
            c.chosen=[]
        skills=strategies(table,width,2*anchors[2][2],2 if t.index>=4 else 0)
        ok=False
        if name!='large box':
            _,ok=plan(c,width,proposals=props)
        if j==0 and ok and n<50005:
            skill=skills[0]
            phase[0]='1   '+skill
            trial(c,width,w,float('inf'))
        elif len(c.hand)==1:
            skill='pinch' if j in (1,3) or width<.028 else 'angled enclosure'
            axis=c.chosen[0].axis if ok else -UP
            p=anchors[2].copy()
            if ok:p[:2]+=.2*(c.pick[2]-p)[:2]
            pick_one(a,p,width,j,axis)
        else:
            skill='closed-hand squeeze' if skills[0]=='closed-hand squeeze' else 'scoop and support'
            picks={i:.8*p+.2*c.pick[i] if ok else p for i,p in anchors.items()}
            pair_motion(a,picks,skill,j)
        if coach is not None:coach.remember(skill,good>=150)
        attempts.append((skill,good))
        print(name,j+1,skill,'GraspNet' if ok else 'IK fallback',len(props),'hold',good/50,flush=True)
        if good>=150:break
    t.advance=advance
    return n,t,name,grams,frames,(None,good>=150),attempts

if __name__=='__main__':
    import sys
    from pathlib import Path
    from rocky_graspnet import Baseline
    base=Path(__file__).resolve().parents[3]
    model=Baseline(base/'graspnet-baseline',base/'checkpoint-rs.tar')
    with np.load(max(Path('pickup_runs').glob('*/latest.npz'),key=lambda p:p.stat().st_mtime)) as saved:
        w=saved['weights']
    for i in list(map(int,sys.argv[1:])) or range(8):
        run(50000+i,model,w)
