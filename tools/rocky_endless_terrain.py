"""Periodic terrain courses for continued training from Rocky checkpoint 770."""
import math
import numpy as np
import torch
import mujoco
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers import RewardTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.rocky_v2.env_cfgs import _configure_rocky_floor
from mjlab.tasks.velocity.config.rocky_v2.terrain import terrain_env, terrain_agent
from mjlab.tasks.velocity.config.rocky_v2.imitation import WaveRunner

TASK = 'Mjlab-Velocity-Endless-Rocky-V2'
EXPERIMENT = 'rocky_v2_endless'
LANES = ('flat', 'mats', 'ramp', 'ridges', 'waves')
PERIOD = 4.0
SPACING = 8.0
HALF_LENGTH = 6.0
HALF_WIDTH = 3.0

def wave_height(x, y):
    return .05*(.5-.25*np.cos(2*np.pi*x/.8+.5*np.sin(2*np.pi*y/2))
                +.15*np.sin(2*np.pi*(x+y/2))+.10*np.cos(2*np.pi*(x/.5-y)))

def add_course(spec):
    _configure_rocky_floor(spec)
    ground=spec.body('terrain')
    def tile(name,lane,x0,x1,z0,z1,color,y=0.,width=6.):
        low,high=max(-3.,y-width/2),min(3.,y+width/2)
        if high<=low:return
        y,width=(low+high)/2,high-low
        angle=-math.atan2(z1-z0,x1-x0)
        depth=max(.025,max(z0,z1)/(2*math.cos(angle))+.002)
        ground.add_geom(name=name,type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=((x0+x1)/2-depth*math.sin(angle),lane*SPACING+y,(z0+z1)/2-depth*math.cos(angle)),
            size=(math.hypot(x1-x0,z1-z0)/2,width/2,depth),
            quat=(math.cos(angle/2),0,math.sin(angle/2),0),
            contype=128,conaffinity=95,friction=(1.,.005,.0001),group=0,rgba=(*color,1.))
    rise=.5*math.tan(math.radians(8))
    for k in range(-6,6):
        tile(f'mat_{k}',1,k+.4,k+.8,.05,.05,(.25,.47,.46))
        tile(f'ramp_up_{k}',2,k,k+.5,0,rise,(.42,.51,.60))
        tile(f'ramp_down_{k}',2,k+.5,k+1,rise,0,(.36,.45,.53))
        for shift in [-4.,0.,4.]:
            for offset,side in [(.15,-1.),(.65,1.)]:
                tile(f'ridge_{k}_{shift}_{offset}',3,k+offset,k+offset+.1,.05,.05,
                     (.58,.48,.33),y=shift+side,width=1.6)
    # 50 mm cells keep a limb's collision search within Warp's per-pair capacity.
    x,y=np.meshgrid(np.linspace(-6,6,241),np.linspace(-3,3,121))
    heights=wave_height(x,y)
    hf=spec.add_hfield(name='endless_waves',size=[6,3,.0505,.02],nrow=121,ncol=241,
                      userdata=((heights+.0005)/.0505).astype(np.float32).ravel().tolist())
    ground.add_geom(name='waves',type=mujoco.mjtGeom.mjGEOM_HFIELD,hfieldname=hf.name,
                    pos=(0,4*SPACING,-.0005),contype=128,conaffinity=95,
                    friction=(1.,.005,.0001),group=0,rgba=(.32,.54,.46,1.))

def reset_course(env,env_ids):
    if env_ids is None:env_ids=torch.arange(env.num_envs,device=env.device)
    lane=env_ids%5
    origins=env.scene.env_origins
    origins[env_ids,0]=torch.empty(len(env_ids),device=env.device).uniform_(-.025,.025)
    origins[env_ids,1]=lane*SPACING
    elevations=torch.tensor([0.,.05,.5*math.tan(math.radians(8)),.05,.05],device=env.device)
    origins[env_ids,2]=elevations[lane]
    reset_scene_to_default(env,env_ids)
    for name in ['_rocky_v2_foot_swing_ema','_rocky_v2_foot_lift_ema']:
        if hasattr(env,name):getattr(env,name)[env_ids]=0
    if hasattr(env,'_rocky_v2_foot_stance_heights'):
        env._rocky_v2_foot_stance_heights[env_ids]=elevations[lane,None]
    if not hasattr(env,'_course_distance'):
        env._course_distance=torch.zeros((env.num_envs,2),device=env.device)
    env._course_distance[env_ids]=0

def wrap_course(env,env_ids):
    # Use the integrated qpos, not xpos, which is one substep behind here.
    q=env.sim.data.qpos
    xy=q[:,:2]
    centers=torch.zeros_like(xy)
    centers[:,1]=(torch.arange(env.num_envs,device=env.device)%5)*SPACING
    shift=torch.floor((xy-centers+PERIOD/2)/PERIOD)*PERIOD
    q[:,:2]-=shift
    env._course_distance+=shift
    # Velocities, orientations, joint targets and stride phase remain unchanged.
    # The environment's forward() refreshes contacts and sensors after this event.
    env.extras['log']['Metrics/course_wraps']=(env._course_distance.abs().sum(1)/PERIOD).mean()

def direction_reward(env):
    velocity=env.scene['robot'].data.root_link_lin_vel_w
    value=(velocity[:,1]/.045).square()
    env.extras['log']['Metrics/lateral_speed_m_s']=velocity[:,1].abs().mean()
    for i,lane in enumerate(LANES):
        env.extras['log'][f'Terrain/{lane}_forward_m_s']=velocity[i::5,0].mean()
    return value

def make_env(play=False):
    cfg=terrain_env(play=play,challenge=True)
    cfg.scene.spec_fn=add_course
    cfg.scene.num_envs=1 if play else 128
    cfg.episode_length_s=3600. if play else 90.
    cfg.events['reset_scene']=EventTermCfg(func=reset_course,mode='reset')
    cfg.events['periodic_course']=EventTermCfg(func=wrap_course,mode='step')
    cfg.rewards['lateral_drift']=RewardTermCfg(func=direction_reward,weight=-.5)
    return cfg

def make_agent():
    cfg=terrain_agent(challenge=True)
    cfg.experiment_name=EXPERIMENT
    cfg.save_interval=25
    return cfg

register_mjlab_task(TASK,env_cfg=make_env(),play_env_cfg=make_env(True),
                   rl_cfg=make_agent(),runner_cls=WaveRunner)
