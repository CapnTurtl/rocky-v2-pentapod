"""Native closed-loop MuJoCo viewer for Rocky V2. No prerecorded states."""
import os, time, sys
from pathlib import Path
root = Path.cwd() / "rocky_results"
root.mkdir(exist_ok=True)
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
challenge = '--gentle' not in sys.argv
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
if challenge:
    for name in ['mat_a','mat_b','ridge0','ridge1','ridge2','ridge3']:
        g=m.geom(name).id
        assert abs(m.geom_pos[g,2]+m.geom_size[g,2]-.05)<1e-7
    for name in ['up','down']:
        assert abs(np.rad2deg(2*np.arccos(m.geom_quat[m.geom(name).id,0]))-8)<1e-6
    print("Confirmed both mats and 4 ridges at 50 mm and both inclines at 8 degrees",flush=True)
base=m.body('robot/Base_Link').id
wave_id=m.geom('waves').id
first_wave=False
print("Waves",m.hfield_nrow[0],m.hfield_ncol[0],"peak mm",round((m.hfield_data.max()*m.hfield_size[0,2]+m.geom_pos[wave_id,2])*1000,1),flush=True)
d=mj.MjData(m)
scale=np.array([cfg.actions["joint_pos"].scale[name] for name in ROCKY_V2_LEG_JOINTS])
previous=np.zeros(15)
lane=4
names=["Flat","Mats  5 cm","Ramp  8 deg","Ridges  5 cm"] if challenge else ["Flat","Mats  6 & 10 mm","Ramp  2.9 deg","Ridges  4-10 mm"]
names.append('Waves  5 cm' if challenge else 'Waves  1.5 cm')
def reset():
    global n
    mj.mj_resetDataKeyframe(m,d,m.key('init_state').id)
    d.qpos[1]=lane*terrain.SPACING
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

paused=False
restart=False
def key(code):
    global paused,restart,lane
    if 49<=code<=53:
        lane=code-49
        restart=True
    if code==32: paused=not paused
    if code in [82,259]: restart=True

with mj.viewer.launch_passive(m,d,key_callback=key,show_left_ui=False,show_right_ui=False) as view:
    with view.lock():
        view.opt.geomgroup[:]=[1,1,0,0,0,0]
        view.opt.sitegroup[:]=0
        view.cam.azimuth=73
        view.cam.elevation=-25
        view.cam.distance=1.61
        view.cam.lookat[:]=[.20,lane*terrain.SPACING,.17]
    center=d.qpos[:2].copy()
    due=time.perf_counter()
    start=due
    lasttext=None
    print('Live MuJoCo started',step_id,'Hz',1/dt,flush=True)
    while view.is_running():
        with view.lock():
            if restart or abs(d.time-n*dt)>dt/2:
                reset()
                restart=False
                center=d.qpos[:2].copy()
                view.cam.lookat[:]=[.20,lane*terrain.SPACING,.17]
                print("Lane",names[lane],flush=True)
                due=time.perf_counter()
                start=due
            if not paused:
                control()
                if not first_wave and lane==4 and any(wave_id in c.geom for c in d.contact):
                    print('Foot contact with rolling terrain at',d.time,flush=True)
                    first_wave=True
                if n in [50,450,500,1500] or n%3000==0:
                    print('live',round(d.time,2),'wall',round(time.perf_counter()-start,2),
                          'xyz',d.qpos[:3].round(4),'tilt',round(float(np.rad2deg(np.arccos(np.clip(d.xmat[base,8],-1.,1.)))),2),flush=True)
            view.opt.geomgroup[:]=[1,1,0,0,0,0]
            follow=(d.qpos[:2]-center)*.10
            view.cam.lookat[:2]+=follow
            center+=follow
        label=(int(d.time),paused,lane)
        if label!=lasttext:
            state='Paused' if paused else 'Live'
            view.set_texts((None,None,f'{names[lane]}    /    PPO {step_id}    /    {state} {int(d.time)} s\n1 Flat    2 Mats    3 Ramp    4 Ridges    5 Waves    R Restart',''))
            lasttext=label
        view.sync()
        due+=dt
        now=time.perf_counter()
        if now-due>.1: due=now
        time.sleep(max(0.,due-now))
