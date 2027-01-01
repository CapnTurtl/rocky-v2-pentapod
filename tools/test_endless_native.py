"""Native closed-loop MuJoCo viewer for Rocky V2. No prerecorded states."""
import os, time, sys
from pathlib import Path
root = Path(__file__).resolve().parent
os.environ["WARP_CACHE_PATH"] = str(root/"warp_cache")
import numpy as np
import mujoco as mj
import mujoco.viewer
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
from rocky_endless_terrain import make_env,SPACING,PERIOD
cfg=make_env(play=True)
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



import json
terrain_groups=np.array([1,0,0,0,0,0],dtype=np.uint8)
# Geometry must repeat under both period translations, including wave slopes.
rng=np.random.default_rng(8)
for lane in range(5):
 for k in range(25):
  x,y=rng.uniform(-1.9,1.9,2)
  hits=[]
  for dx,dy in [(0,0),(4,0),(0,4)]:
   # Keep all probes inside the explicitly built region.
   py=y if dy==0 else y-4 if y>1 else y+4
   if abs(py)>2.9:continue
   hit=np.array([-1],dtype=np.int32)
   h=mj.mj_ray(m,d,np.array([x+dx,lane*SPACING+py,1.]),np.array([0.,0.,-1.]),terrain_groups,True,-1,hit)
   hits.append(h)
  assert np.ptp(hits)<2e-6,(lane,x,y,hits)
print('Periodic terrain ray checks passed',m.ngeom,flush=True)
out={}
for lane,name in enumerate(['flat','mats','ramp','ridges','waves']):
 reset()
 d.qpos[0]=1.85
 d.qpos[1]=lane*SPACING
 d.qpos[2]+=[0,.05,.5*np.tan(np.radians(8)),.05,.05][lane]
 mj.mj_forward(m,d)
 start=d.qpos[:3].copy()
 wraps=np.zeros(2);tilts=[]
 for t in range(600):
  control()
  xy=d.qpos[:2]-[0,lane*SPACING]
  shift=np.floor((xy+2)/4)*4
  d.qpos[:2]-=shift
  wraps+=shift
  mj.mj_forward(m,d)
  tilt=float(np.degrees(np.arccos(np.clip(d.xmat[base,8],-1,1))))
  tilts.append(tilt)
  assert np.isfinite(d.qpos).all()
  if tilt>35:break
 out[name]={'seconds':d.time,'distance':(d.qpos[:2]+wraps-start[:2]).tolist(),'wrap':wraps.tolist(),'peak_tilt':max(tilts)}
 print(name,out[name],flush=True)
mj.mj_saveModel(m,str(root/'endless_scene.mjb'),None)
(root/f'endless_eval_{step_id}.json').write_text(json.dumps(out,indent=2))
