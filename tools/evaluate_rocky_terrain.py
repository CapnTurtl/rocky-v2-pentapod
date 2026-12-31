"""Evaluate one policy on five courses at 50 Hz and save the trajectories."""
import os, time, sys
from pathlib import Path
root = Path.cwd() / "rocky_results"
root.mkdir(exist_ok=True)
os.environ["WARP_CACHE_PATH"] = str(root/"warp_cache")
import numpy as np
import mujoco as mj
import torch
from torch import nn
torch.set_num_threads(1)
import mjlab.tasks
from mjlab.tasks.registry import load_env_cfg
from mjlab.scene import Scene
from mjlab.tasks.velocity.config.rocky_v2 import terrain
from mjlab.tasks.velocity.config.rocky_v2.imitation import TASK, encode_clock, SPEED
from mjlab.asset_zoo.robots.rocky_v2.rocky_v2_constants import ROCKY_V2_LEG_JOINTS
from rsl_rl.modules.normalization import EmpiricalNormalization

source = Path(sys.argv[1])
saved = torch.load(source, weights_only=True, map_location='cpu')
step_id = int(saved['iter'])
actor = saved['actor_state_dict']
norm = EmpiricalNormalization(78).eval()
norm.load_state_dict({k.removeprefix("obs_normalizer."): v for k,v in actor.items() if k.startswith("obs_normalizer.")})
net = nn.Sequential(nn.Linear(78,512), nn.ELU(), nn.Linear(512,256), nn.ELU(),
                    nn.Linear(256,128), nn.ELU(), nn.Linear(128,15)).eval()
net.load_state_dict({k[4:]: v for k,v in actor.items() if k.startswith("mlp.")})
print("Policy loaded", source, flush=True)
challenge="--challenge" in sys.argv
prefix="terrain50" if challenge else "terrain"
cfg = load_env_cfg(terrain.CHALLENGE_TASK if challenge else terrain.TASK, play=True)
scene = Scene(cfg.scene,device='cpu')
m = scene.compile()
opt = cfg.sim.mujoco
m.opt.timestep = opt.timestep
m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
m.opt.impratio = opt.impratio
m.opt.iterations = opt.iterations
m.opt.ls_iterations = opt.ls_iterations
dt = m.opt.timestep * cfg.decimation
assert abs(dt-.02)<1e-8
assert tuple(m.joint(i).name.split('/')[-1] for i in range(1,m.njnt)) == tuple(ROCKY_V2_LEG_JOINTS)
assert list(m.actuator_trnid[:,0]) == list(range(1,16))
m.vis.global_.fovy=41
m.vis.quality.shadowsize=2048
m.vis.headlight.ambient[:]=[.48,.48,.5]
m.vis.headlight.diffuse[:]=[.45,.46,.47]
m.vis.headlight.specular[:]=[.1,.1,.1]
m.mat_reflectance[:]=0
floor = m.geom('terrain').id
for mat in range(m.nmat):
    if m.mat(mat).name.split('/')[-1]=='grid':
        m.geom_matid[floor]=mat
        m.mat_texrepeat[mat]=[2.2,2.2]
for i in range(m.ngeom):
    n=m.geom(i).name.split('/')[-1]
    if n.endswith('_vis'):
        m.geom_rgba[i,:3]=([.15,.35,.48] if n.startswith("Wrist") else [.18,.21,.24] if n.startswith("Claw") else [.57,.61,.65])
base=m.body('robot/Base_Link').id
d=mj.MjData(m)
scale=np.array([cfg.actions["joint_pos"].scale[name] for name in ROCKY_V2_LEG_JOINTS])
previous=np.zeros(15)
def reset():
    global n
    mj.mj_resetDataKeyframe(m,d,m.key('init_state').id)
    d.ctrl[:]=d.qpos[7:]
    mj.mj_forward(m,d)
    previous.fill(0.)
    n=0
reset()
neutral=d.qpos[7:].copy()
@torch.inference_mode()
def control():
    global n
    rot=d.xmat[base].reshape(3,3)
    state=np.concatenate((rot.T@d.qvel[:3],d.qvel[3:6],-rot[2],d.qpos[7:]-neutral,
                          d.qvel[6:],previous,[SPEED,0.,0.])).astype(np.float32)
    obs=torch.cat((torch.from_numpy(state)[None,:],encode_clock(torch.tensor([n]))),dim=1)
    previous[:]=net(norm(obs))[0].numpy()
    if n==0: print('First command',previous.round(4),flush=True)
    d.ctrl[:]=neutral+scale*previous
    mj.mj_step(m,d,nstep=cfg.decimation)
    mj.mj_forward(m,d)
    n+=1


from mjlab.tasks.velocity.config.rocky_v2.env_cfgs import FOOT_CONTACT_BODY_NAMES, FOOT_BODY_GROUPS
import json
floor_body=m.body('terrain').id
gids=[m.geom('robot/'+s+'_col').id for s in FOOT_CONTACT_BODY_NAMES]
foot={gids[k]:i for i,group in enumerate(FOOT_BODY_GROUPS) for k in group}
ids=[m.site('robot/'+s+'_tip').id for s in FOOT_CONTACT_BODY_NAMES]
terrain_ids=[i for i in range(m.ngeom) if m.geom_bodyid[i]==floor_body]
print('ground:',[m.geom(i).name for i in terrain_ids],flush=True)
out={}
np.savez(root/f'{prefix}_hfield.npz', data=m.hfield_data.reshape(m.hfield_nrow[0],m.hfield_ncol[0]), size=m.hfield_size[0], origin=m.geom_pos[m.geom('waves').id])
for lane,name in enumerate(terrain.LANES):
    if '--waves-only' in sys.argv and name!='waves': continue
    reset()
    d.qpos[1]=terrain.SPACING*lane
    mj.mj_forward(m,d)
    startpos=d.qpos[:3].copy()
    tilt=[]; stance=[]; touched=set(); unwanted=set(); toe=[]; history=[]
    for t in range(1500):
        control()
        p=d.qpos[:3]-startpos
        history.append(d.qpos.copy())
        angle=np.degrees(np.arccos(np.clip(d.xmat[base,8],-1.,1.)))
        tilt.append(angle)
        contacts=np.zeros(5,dtype=bool)
        for c in d.contact:
            g,h=map(int,c.geom)
            if g not in terrain_ids: g,h=h,g
            if g in terrain_ids and h in foot:
                contacts[foot[h]]=True
                touched.add(m.geom(g).name)
            else: unwanted.add((m.geom(g).name,m.geom(h).name))
        stance.append(contacts)
        toe.append(d.site_xpos[ids].copy())
        if not np.isfinite(p).all() or angle>25 or d.qpos[2]<.05:break
    support=np.array(stance)
    result=dict(seconds=round(d.time,3),displacement_m=p.tolist(),peak_tilt_deg=float(max(tilt)),
                mean_tilt_deg=float(np.mean(tilt)),swing_fraction=(1-support.mean(0)).tolist(),
                under3_fraction=float((support.sum(1)<3).mean()),contacts=sorted(touched),other=sorted(unwanted))
    print('RESULT',name,json.dumps(result),flush=True)
    out[name]=result
    np.savez(root/f'{prefix}_{step_id}_{name}.npz',qpos=history,tip=toe,stance=support,tilt=tilt)
target=root/f'{prefix}_{step_id}.json'
if '--waves-only' in sys.argv and target.is_file():
    out={**json.loads(target.read_text()),**out}
target.write_text(json.dumps(out,indent=2))
