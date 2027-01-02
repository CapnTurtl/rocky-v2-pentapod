"""Geometry proposals from a tilted RGB camera in the free-base model."""
import numpy as np
import mujoco as mj
from vision_pick import rays

def inspection_pitch(t):
    # Optional simulated pitch joint. This requires a tilting mount on hardware.
    q=np.empty(4)
    mj.mju_axisAngle2Quat(q,np.array([1.,0.,0.]),np.radians(-58))
    for name in ('a075v_rgb','a075v_depth'):
        k=t.m.camera(name).id
        mj.mju_mulQuat(t.m.cam_quat[k],t.m.cam_quat[k].copy(),q)
    mj.mj_forward(t.m,t.d)

def knobs(t,renderer):
    obs=t.observe(renderer)
    r,g,b=obs['rgb'].astype(float).transpose(2,0,1)
    mask=(r>150)&(g>.48*r)&(g<.88*r)&(b<.30*r)
    px=np.argwhere(mask)
    origin,dirs=rays(t,'a075v_rgb',px,mask.shape)
    hits=origin+dirs*((.058-origin[2])/dirs[:,2:3])
    # Known knob centre height on the table. Exclude flat floor markers.
    from transport_lab import RIGHT,FORWARD
    proposals=[]
    for sign in [-1,1]:
        pts=hits[(sign*(hits@RIGHT)>.15)&(sign*(hits@RIGHT)<.26)&(hits@FORWARD>.16)&(hits@FORWARD<.26)]
        if len(pts)<8:raise ValueError('Insufficient knob visibility')
        proposals.append((pts.min(0)+pts.max(0))*.5)
    a,b=proposals
    width=np.linalg.norm(a-b)
    if not .36<width<.45:raise ValueError('Handle spacing outside grasp range')
    center=(a+b)/2
    direction=(b-a)/width
    return {2:center-.202*direction,3:center+.202*direction}

def load_estimate(t,leg):
    # Vertical reaction inferred from quasi-static motor torque and gravity.
    idx=slice((leg-1)*3,leg*3)
    b=t.d.body(f'Worm{leg}')
    jac=np.zeros((3,t.m.nv))
    mj.mj_jac(t.m,t.d,jac,None,b.xpos-.075*b.xmat.reshape(3,3)[:,2],b.id)
    v=t.robot.v[idx]
    arm=jac[:,v].T
    tau=t.feedback()['effort'][idx]-t.d.qfrc_bias[v]
    return float(np.linalg.lstsq(arm,tau,rcond=.001)[0][2])
