"""Privileged IK teacher for short-range residual PPO."""
import numpy as np
import mujoco as mj

def point(d,leg):
    b=d.body(f'Worm{leg}')
    return b.xpos-.075*b.xmat.reshape(3,3)[:,2]

def prepare(t,rng):
    e=t.robot
    d=t.d
    t.guide=mj.MjData(t.m)
    t.ref=e.neutral.copy()
    t.legs=(2,3) if t.index>=4 else (2,)
    if t.index<4:
        t.ref[3]=-.18
    d.qpos[e.q]=t.ref
    d.ctrl[:15]=t.ref
    mj.mj_forward(t.m,d)
    t.home={leg:point(d,leg).copy() for leg in t.legs}
    center=np.mean(list(t.home.values()),axis=0)
    center[2]=t.origin[2]
    center[:2]+=([.075,0] if t.index<4 else [-.066,-.083])
    center[:2]+=rng.uniform(-.008,.008,2)
    d.joint(t.name+'_free').qpos[:3]=center
    t.origin=center.copy()
    t.target=center+np.array([[0,.05,0],[-.01,.05,0],[.01,.045,0]][t.zone])
    mj.mj_forward(t.m,d)
    t.pick={}
    t.smooth=np.zeros(17)
    t.prev=d.ctrl.copy()

def target(t,a):
    e=t.robot
    d=t.d
    m=t.m
    sim=t.guide
    sec=t.frames*.02
    grip=np.zeros(2)
    for leg in t.legs:
        if sec<4.1 or leg not in t.pick:
            if len(t.legs)==1:
                t.pick[leg]=d.xpos[t.obj].copy()
            else:
                handles=[d.geom(f'handle{t.index}_{k}').xpos for k in (0,1)]
                t.pick[leg]=min(handles,key=lambda p:np.linalg.norm(p-t.home[leg])).copy()
        p=t.pick[leg]
        q=p+t.target-t.origin
        up=np.array([0,0,.08])
        low=np.array([0,0,.015])
        home=t.home[leg]
        path=[home,home,home+up,home+up,p+up,p+low,p+low,p+up,q+up,q+low,q+low,q+up,home+up,home,home]
        times=[0,.6,2,3.2,4.5,5.9,7.3,8.7,10.3,11.7,13,14,15,15.8,17]
        i=np.searchsorted(times,sec,side='right')-1
        f=(sec-times[i])/(times[i+1]-times[i])
        goal=path[i]+(path[i+1]-path[i])*f*f*(3-2*f)
        grip[leg-2]=np.pi/3 if 2<=sec<5.9 or 11.7<=sec<14 else 0
        ids=slice(3*(leg-1),3*leg)
        sim.qpos[:]=d.qpos
        sim.qpos[e.q[ids]]=t.ref[ids]
        for _ in range(4):
            mj.mj_kinematics(m,sim)
            mj.mj_comPos(m,sim)
            pos=point(sim,leg)
            jac=np.zeros((3,m.nv))
            mj.mj_jac(m,sim,jac,None,pos,sim.body(f'Worm{leg}').id)
            J=jac[:,e.v[ids]]
            delta=J.T@np.linalg.solve(J@J.T+.00001*np.eye(3),goal-pos)
            limits=m.jnt_range[m.actuator_trnid[ids,0]]
            sim.qpos[e.q[ids]]=np.clip(sim.qpos[e.q[ids]]+np.clip(delta,-.06,.06),*limits.T)
        t.ref[ids]+=np.clip(sim.qpos[e.q[ids]]-t.ref[ids],-.06,.06)
    t.smooth=.75*t.smooth+.25*np.tanh(a)
    return np.r_[t.ref,grip]+t.smooth*np.r_[[.035,.055,.045]*5,.08,.08]
