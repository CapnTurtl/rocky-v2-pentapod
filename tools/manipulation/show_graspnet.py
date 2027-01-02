import time
from pathlib import Path
import numpy as np
import mujoco as mj
import mujoco.viewer
from rocky_graspnet import Baseline
from rocky_skills import detect,plan
from pickup_session import scene
base=Path(__file__).resolve().parents[3]
engine=Baseline(base/'graspnet-baseline',base/'checkpoint-rs.tar')

def draw(s,g,color):
    def line(a,b):
        geom=s.geoms[s.ngeom]
        mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_CAPSULE,np.ones(3),np.zeros(3),np.eye(3).flatten(),np.array(color,np.float32))
        mj.mjv_connector(geom,mj.mjtGeom.mjGEOM_CAPSULE,.0013,a,b)
        s.ngeom+=1
    p=g.center
    side=g.closing*g.width*.5
    back=p-g.axis*.045
    line(back-side,back+side)
    line(back,back-g.axis*.02)
    for sign in (-1,1):line(back+sign*side,p+sign*side)

def sample(n):
    c,name,width,_=scene(n)
    props=detect(c.lab,engine)
    near=[g for g in props if min(np.linalg.norm(g.center-p) for p in c.pick.values())<.045]
    skills,ok=plan(c,width,proposals=near)
    chosen=c.chosen if ok else []
    print(name,len(props),len(near),skills,ok,flush=True)
    return c.lab,name,near,chosen

if __name__=='__main__':
    import sys
    if '--check' in sys.argv:
        for i in range(50000,50005):sample(i)
        sys.exit()
    t,name,near,chosen=sample(int(sys.argv[1]) if len(sys.argv)>1 else 50000)
    keys=[]
    with mj.viewer.launch_passive(t.m,t.d,key_callback=keys.append,show_left_ui=False,show_right_ui=False) as v:
        v.opt.geomgroup[:]=t.opt.geomgroup
        v.opt.sitegroup[:]=0
        v.cam.lookat[:]=t.origin+[0,0,.04]
        v.cam.distance=.39
        v.cam.azimuth=110
        v.cam.elevation=-30
        show=True
        while v.is_running():
            with v.lock():
                while keys:
                    k=keys.pop()
                    if k==67:
                        v.cam.type=0 if v.cam.type==2 else 2
                        v.cam.fixedcamid=t.m.camera('a075v_rgb').id
                    if k==71:show=not show
                s=v.user_scn
                s.ngeom=0
                shown=[]
                if show:
                    for g in sorted(near,key=lambda x:-x.score):
                        if any(np.linalg.norm(g.center-h.center)<.012 for h in shown+chosen):continue
                        draw(s,g,[.1,.72,1,.65])
                        shown.append(g)
                        if len(shown)>=5:break
                for g in chosen:draw(s,g,[.24,1,.22,1])
            v.set_texts((None,None,f'GraspNet   /   {name}   /   {len(near)} nearby proposals\nBlue   candidates      Green   IK selection      G   toggle      C   camera',''))
            v.sync()
            time.sleep(.03)
