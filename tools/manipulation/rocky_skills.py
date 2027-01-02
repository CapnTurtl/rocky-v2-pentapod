"""Grasp proposals in metres, world frame. Z up. No implicit detector fallback."""
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
import mujoco as mj
from vision_pick import rays

def openings(t):
    # Inscribed diameter at the narrowest finger vertex in the distal contact band.
    m=t.m
    d=mj.MjData(m)
    d.qpos[:]=t.d.qpos
    result=[]
    for deg in range(0,61,5):
        d.qpos[t.robot.finger_q]=np.radians(deg)
        mj.mj_forward(m,d)
        diam=[]
        for i in (2,3):
            b=d.body(f'Worm{i}')
            for j in (1,2,3):
                g=d.geom(f'Claw{i}_{j}_col')
                k=m.geom_dataid[g.id]
                a=m.mesh_vertadr[k]
                v=m.mesh_vert[a:a+m.mesh_vertnum[k]]
                p=(v@g.xmat.reshape(3,3).T+g.xpos-b.xpos)@b.xmat.reshape(3,3)
                distal=p[p[:,2]<p[:,2].min()+.025]
                diam.append(2*np.linalg.norm(distal[:,:2],axis=1).min())
        result.append(min(diam))
    return np.array(result)

@dataclass
class Proposal:
    center: np.ndarray
    axis: np.ndarray
    width: float
    score: float
    source: str
    closing: np.ndarray = None

def detector(checkpoint):
    from gsnet import create_detector
    engine=create_detector(SimpleNamespace(checkpoint_path=str(checkpoint),
        max_gripper_width=.10,gripper_height=.03,vis=False))
    if not engine:raise RuntimeError('AnyGrasp initialization failed')
    return engine

def detect(t,engine):
    with mj.Renderer(t.m,240,320) as sensor:
        depth=t.observe(sensor)['depth_m']
    px=np.argwhere(np.isfinite(depth)&(depth>0))
    if not len(px):return []
    o,v=rays(t,'a075v_depth',px,depth.shape)
    R=t.d.camera('a075v_depth').xmat.reshape(3,3)@np.diag([1,-1,-1])
    points=(v@R)*depth[tuple(px.T)][:,None]
    group=engine.get_grasp(np.ascontiguousarray(points,np.float32),
        dict(dense_grasp=False,collision_detection=True,region_steering=None,
             approach_steering=None,approach_thresh=np.pi))
    if group is None:return []
    return [Proposal(o+R@g.translation,R@g.rotation_matrix[:,0],float(g.width),
                     float(g.score),getattr(engine,'source','AnyGrasp'),R@g.rotation_matrix[:,1]) for g in group]

def strategies(table,width,height,handles=0):
    if handles==2:return ['paired handles']
    if height<.012:return ['scoop and support']
    if width<table[0]+.005:return ['fingertip pinch','scoop and support']
    if width+.01>table[-1]:return ['closed-hand squeeze','scoop and support']
    return ['enclose']+(['tip and regrasp'] if height>1.4*width else [])

def plan(c,width,engine=None,proposals=None):
    from ik_guide import point
    table=openings(c.lab)
    if proposals is None:proposals=detect(c.lab,engine) if engine is not None else [
        Proposal(p,np.array([0.,0.,-1.]),width,1.,'local RGB') for p in c.pick.values()]
    skills=strategies(table,width,2*next(iter(c.pick.values()))[2],len(c.pick))
    if skills[0] not in ('enclose','paired handles'):
        return skills,False
    c.chosen=[]
    selected={}
    widths=[]
    for leg,p in c.pick.items():
        options=[]
        for g in proposals:
            dist=np.linalg.norm(g.center-p)
            if dist>.045 or g.axis[2]>-.87 or not 0<g.width<=table[-1]-.010:continue
            if not np.isfinite([dist,g.score,*g.axis]).all():continue
            options.append((g.score-dist*12-.5*(1+g.axis[2]),g))
        if not options:return skills,False
        g=max(options,key=lambda x:x[0])[1]
        c.chosen.append(g)
        selected[leg]=np.r_[g.center[:2],p[2]]
        widths.append(max(g.width,width))
    # Dry-run IK before changing the actual joint targets.
    ref,ctrl=c.ref.copy(),c.control.copy()
    try:
        for z in (.012,.073):
            targets={leg:p+[0,0,z] for leg,p in selected.items()}
            for _ in range(90):c.solve(targets)
            if any(np.linalg.norm(point(c.sim,i)-p)>.035 for i,p in targets.items()):
                return skills,False
    finally:
        c.ref[:],c.control[:]=ref,ctrl
    required=np.interp(max(widths)+.010,table,np.radians(np.arange(0,61,5)))
    c.opening=min(np.pi/3,max(.93,required+.11))
    c.pick=selected
    return skills,True

if __name__=='__main__':
    import argparse
    from pathlib import Path
    from pickup_session import scene,trial
    parser=argparse.ArgumentParser()
    parser.add_argument('--anygrasp',type=Path)
    parser.add_argument('--seeds',nargs='+',type=int,default=list(range(50000,50005)))
    args=parser.parse_args()
    model=detector(args.anygrasp) if args.anygrasp else None
    print('AnyGrasp' if model else 'Local RGB proposals only',flush=True)
    path=max(Path('pickup_runs').glob('*/latest.npz'),key=lambda p:p.stat().st_mtime)
    with np.load(path) as saved:weights=saved['weights']
    for seed in args.seeds:
        c,name,width,_=scene(seed)
        skills,ready=plan(c,width,model)
        print(seed,name,round(width*1000),skills,trial(c,width,weights,float('inf'))[1] if ready else 'deferred',flush=True)
