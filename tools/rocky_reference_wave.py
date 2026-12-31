from pathlib import Path
import math
import json
import numpy as np
import mujoco as mj
root=Path.cwd() / "rocky_results"
root.mkdir(exist_ok=True)
import os
os.environ["WARP_CACHE_PATH"]=str(root/"warp_cache")
from mjlab.tasks.registry import load_env_cfg
from mjlab.scene import Scene
import mjlab.tasks
cfg=load_env_cfg("Mjlab-Velocity-Flat-Rocky-V2", play=True)
scene=Scene(cfg.scene,device="cpu")
m=scene.compile()
d=mj.MjData(m)
m.opt.timestep=cfg.sim.mujoco.timestep
m.opt.integrator=mj.mjtIntegrator.mjINT_IMPLICITFAST
m.opt.cone=mj.mjtCone.mjCONE_ELLIPTIC
m.opt.impratio=10
m.opt.iterations=10
m.opt.ls_iterations=20
# Scripted foot paths to check gait feasibility with the real collision model.
# Only set servo targets. The free body and joints move under MuJoCo dynamics.
feet=[['Claw1'],['Claw2_1','Claw2_2','Claw2_3'],['Claw3_1','Claw3_2','Claw3_3'],['Claw4'],['Claw5']]
ids=[[m.site('robot/'+name+'_tip').id for name in f] for f in feet]
foot_geoms=[[m.geom('robot/'+name+'_col').id for name in f] for f in feet]
base=m.body('robot/Base_Link').id
foot_map={g:i for i,gs in enumerate(foot_geoms) for g in gs}
floor_id=m.geom("terrain").id
def centers(x):
    return np.array([x.site_xpos[ix].mean(axis=0) for ix in ids])
def tilt(x):
    return np.degrees(np.arccos(np.clip(x.xmat[base,8],-1,1)))
mj.mj_resetDataKeyframe(m,d,0)
mj.mj_forward(m,d)
neutral=d.qpos[7:].copy()
xyz0=centers(d)
ik=mj.MjData(m)
mj.mj_resetDataKeyframe(m,ik,0)
def solve(goal):
    # Five independent 3x3 Jacobians at the centers of the five end effectors.
    for count in range(5):
        mj.mj_fwdPosition(m,ik)
        x=centers(ik)
        error=goal-x
        if abs(error).max()<.00001:break
        jac=np.cross(ik.xaxis[1:].reshape(5,3,3),x[:,None,:]-ik.xanchor[1:].reshape(5,3,3))
        dq=np.linalg.solve(jac.transpose(0,2,1),error[:,:,None]).reshape(-1)
        ik.qpos[7:]+=np.clip(dq,-.16,.16)
        ik.qpos[7:]=np.clip(ik.qpos[7:],m.jnt_range[1:,0]+.008,m.jnt_range[1:,1]-.008)
    return ik.qpos[7:].copy()
def make_path(period,pace,swing,lift,sequence):
    count=round(period/.02)
    out=[]
    phases=np.argsort(sequence)/5.
    ik.qpos[7:]=neutral
    for j in range(count):
        phase=(j/count-phases)%1.
        u=np.minimum(phase/swing,1.)
        # Smooth lift and land, horizontal speed matches stance at both ends.
        x=pace*period*((1+swing)*.5-phase - (1-u+np.sin(2*np.pi*u)/(2*np.pi)))
        z=lift*np.sin(np.pi*u)**2
        goal=xyz0.copy()
        goal[:,0]+=x
        goal[:,2]+=z
        out.append(solve(goal))
    return np.array(out)
def simulate(period,pace,swing,lift,sequence,save=''):
    path=make_path(period,pace,swing,lift,sequence)
    mj.mj_resetDataKeyframe(m,d,0)
    mj.mj_forward(m,d)
    actual_heights=[]; obs=[]; prev=np.zeros(15); positions=[]; hat=[]; contacts=[]; peak=[]; heights=[]; strikes=set()
    vlocal={}
    for g in foot_map:
        mid=m.geom_dataid[g]
        start=m.mesh_vertadr[mid]
        vlocal[g]=m.mesh_vert[start:start+m.mesh_vertnum[mid]].astype(np.float64)
    for j in range(450):
        # Smoothly enter the cycle after standing for 0.4 seconds.
        phase=j-20
        alpha=.5-.5*math.cos(math.pi*np.clip(phase/40.,0,1))
        ref=path[phase%len(path)]
        rot=d.xmat[base].reshape(3,3)
        obs.append(np.r_[rot.T@d.qvel[:3],d.qvel[3:6],-rot[2,:],d.qpos[7:]-neutral,d.qvel[6:],prev,.11,0.,0.])
        d.ctrl[:]=neutral+alpha*(ref-neutral)
        prev=(d.ctrl-neutral)/np.tile([.25,.6,.25],5)
        for _ in range(4):
            mj.mj_step(m,d)
            peak.append(d.actuator_force.copy())
        mj.mj_forward(m,d)
        hat.append(tilt(d))
        positions.append(d.qpos.copy())
        on=np.zeros(5)
        for c in d.contact:
            if floor_id in c.geom:
                gid=c.geom[1] if c.geom[0]==floor_id else c.geom[0]
                if gid in foot_map:on[foot_map[gid]]=1
                else:strikes.add(m.geom(gid).name)
            else: strikes.add((m.geom(c.geom[0]).name,m.geom(c.geom[1]).name))
        contacts.append(on)
        actual_heights.append([min(np.min(vlocal[g]@d.geom_xmat[g].reshape(3,3)[2])+d.geom_xpos[g,2] for g in gs) for gs in foot_geoms])
        heights.append([d.site_xpos[ix,2].min() for ix in ids])
        if hat[-1]>25:break
    q=np.array(positions)
    hh=np.array(heights)
    pp=np.abs(peak)
    print('WAVE',period,pace,swing,lift,'seconds',round(d.time,2),'xyz',q[-1,:3].round(3),'tilt peak',round(max(hat),2),'stance',np.mean(contacts,axis=0).round(2),'tip maxima mm',np.round(hh.max(axis=0)*1000),'max Nm',round(pp.max(),3),'limit %',round(100*(pp>.9999).mean(),2),'strikes',strikes,flush=True)
    if save:
        np.savez(root/(save+'.npz'),qpos=q,observations=obs,mesh_z=actual_heights,contacts=contacts,tilt=hat,tip_heights=heights,torque=peak,cycle=path)
simulate(2.0, .045, .36, .070, [1,3,5,2,4], save="rocky_wave")
