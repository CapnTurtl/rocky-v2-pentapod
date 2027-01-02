"""Experimental whole-robot walk/grip task. No manipulation policy is trained.

Seventeen actions control 15 walking joints and two synchronized grippers.
The existing 78-input walking actor can supply the first 15 actions unchanged.
"""
from pathlib import Path
import copy
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from fast_spaces import Box

HERE=Path(__file__).resolve().parent

class RockyWalkGrip:
    def __init__(self, shape='sphere', drive=None, mass=.05, camera=False, setup_scene=None):
        source=HERE/'gripper_builder_fast.py'
        ns={'__file__':str(source)}
        exec(compile(source.read_text().split("if '--test' in sys.argv:")[0],str(source),'exec'),ns)
        root=ET.parse(ns['xml'].with_name('rocky_camera.xml') if camera else ns['xml']).getroot()
        root.find('compiler').set('meshdir',str(ns['xml'].parent/'meshes'))
        root.find('option').set('timestep','.001')
        root.find('option').set('iterations','60')
        self.names=list(ns['home'])
        self.neutral=np.radians(list(ns['home'].values()))
        self.scale=np.array([.25,.60,.25]*5)
        act=ET.SubElement(root,'actuator')
        for name in self.names:
            ET.SubElement(act,'position',name=name+'_servo',joint=name,kp='10',kv='.3',forcerange='-1 1')
        self.drive = drive
        if drive is not None:
            drive.install(root, ns['root'], act)
        else:
            for name in ns['fingers']:
                body=root.find(f'.//body[@name="{name}"]')
                for joint in ns['root'].findall(f'.//body[@name="{name}"]/joint'):
                    body.append(copy.deepcopy(joint))
            root.append(copy.deepcopy(ns['root'].find('equality')))
            for actuator in ns['root'].find('actuator'):act.append(copy.deepcopy(actuator))
        world=root.find('worldbody')
        obj=ET.SubElement(world,'body',name='object',pos='.65 0 .025')
        ET.SubElement(obj,'freejoint',name='object_free')
        ET.SubElement(obj,'geom',name='object',type=shape,size={'sphere':'.025','box':'.025 .025 .025','cylinder':'.025 .025'}[shape],mass=str(mass),rgba='.92 .48 .15 1',contype='256',conaffinity='223',friction='.8 .005 .0001',condim='4')
        ET.SubElement(world,'site',name='place_target',type='cylinder',pos='.85 .18 .001',size='.04 .001',rgba='.1 .8 .5 .7')
        if setup_scene is not None:
            setup_scene(root)
        self.model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
        self.data=mj.MjData(self.model)
        self.q=np.array([self.model.joint(n).qposadr[0] for n in self.names])
        self.v=np.array([self.model.joint(n).dofadr[0] for n in self.names])
        self.fingers=ns['fingers']
        self.finger_q=np.array([self.model.joint(n+'_drive').qposadr[0] for n in self.fingers])
        self.play_q=None if drive else np.array([self.model.joint(n+'_play').qposadr[0] for n in self.fingers])
        self.object_q=self.model.joint('object_free').qposadr[0]
        self.object_v=self.model.joint('object_free').dofadr[0]
        self.object_gid=self.model.geom('object').id
        self.finger_gids=[self.model.geom(n+'_col').id for n in self.fingers]
        self.action_space=Box(shape=(17,),low=-np.inf,high=np.inf,dtype='float32')
        self.command=np.array([.045,0.,0.])
        self.target=np.array([.85,.18,.025])
        self.previous=np.zeros(15);self.steps=0
        self.contacts=np.zeros(6);self.lifted=False;self.success_count=0

    def reset(self,seed=None):
        rng=np.random.default_rng(seed)
        mj.mj_resetData(self.model,self.data)
        self.data.qpos[:7]=[0,0,.29,1,0,0,0]
        self.data.qpos[self.q]=self.neutral
        self.data.qpos[self.object_q:self.object_q+3]=[.65,float(rng.uniform(-.03,.03)),.025]
        self.data.ctrl[:15]=self.neutral
        self.data.ctrl[15:]=0
        self.previous.fill(0);self.steps=0;self.lifted=False;self.success_count=0
        mj.mj_forward(self.model,self.data)
        return self.observe(),self.info()

    def clock(self):
        elapsed=self.steps-20
        ramp=.5-.5*np.cos(np.pi*np.clip(elapsed/40,0,1))
        args=(elapsed%100)*np.arange(1,11)*2*np.pi/100
        return np.r_[ramp*np.sin(args),ramp*np.cos(args),ramp]

    def mesh_offsets(self):
        if self.drive is None:
            return self.data.qpos[self.play_q]
        shafts = [self.data.joint(f'shaft{i}').qpos[0] for i in (2, 3)]
        return self.data.qpos[self.finger_q] - np.repeat(shafts, 3)/self.drive.ratio

    def observe(self):
        R=self.data.body('Base_Link').xmat.reshape(3,3)
        base=self.data.body('Base_Link').xpos
        obj=self.data.qpos[self.object_q:self.object_q+3]
        self.contacts.fill(0)
        for c in self.data.contact:
            if self.object_gid in c.geom and c.dist<.0005:
                for i,g in enumerate(self.finger_gids):
                    if g in c.geom:self.contacts[i]=1
        walking=np.r_[R.T@self.data.qvel[:3],self.data.qvel[3:6],-R[2],
                      self.data.qpos[self.q]-self.neutral,self.data.qvel[self.v],self.previous,self.command,self.clock()].astype(np.float32)
        task=np.r_[R.T@(obj-base),R.T@(self.target-base),
                   R.T@self.data.qvel[self.object_v:self.object_v+3],
                   self.data.qpos[self.finger_q],self.mesh_offsets(),
                   self.contacts,float(self.lifted)].astype(np.float32)
        return {'locomotion':walking,'task':task}

    def info(self):
        obj=self.data.qpos[self.object_q:self.object_q+3]
        return {'object_position':obj.copy(),'contacts':self.contacts.copy(),
                'lifted':self.lifted,'success':self.success_count>=25,
                'tilt_deg':float(np.degrees(np.arccos(np.clip(self.data.body('Base_Link').xmat[8],-1,1))))}

    def step(self,action):
        action=np.asarray(action,float)
        if action.shape!=(17,) or not np.isfinite(action).all():raise ValueError('Expected 17 finite actions')
        # Match the transferred actor's training action convention.
        self.previous[:]=action[:15]
        self.data.ctrl[:15]=self.neutral+self.scale*action[:15]
        self.data.ctrl[15:]=np.clip((action[15:]+1)/2,0,1)*np.radians(60)
        mj.mj_step(self.model,self.data,nstep=20)
        mj.mj_forward(self.model,self.data)
        self.steps+=1
        obs=self.observe();info=self.info()
        obj=info['object_position']
        grasp=max(self.contacts[:3].sum(),self.contacts[3:].sum())>=2
        self.lifted|=bool(grasp and obj[2]>.065)
        released=self.contacts.sum()==0
        placed=np.linalg.norm(obj-self.target)<.035
        settled=np.linalg.norm(self.data.qvel[self.object_v:self.object_v+6])<.08
        success=self.lifted and released and placed and settled
        self.success_count=self.success_count+1 if success else 0
        distance=np.linalg.norm(obj[:2]-self.data.qpos[:2])
        reward=2*np.exp(-distance/.35)+2*grasp+4*self.lifted*np.exp(-np.linalg.norm(obj-self.target)/.2)
        reward-=.01*info['tilt_deg']**2
        reward+=10*(self.success_count==25)
        done=info['tilt_deg']>30 or self.data.qpos[2]<.10 or self.success_count>=25
        return obs,float(reward),bool(done),self.steps>=3000,self.info()

if __name__=='__main__':
    import torch
    from torch import nn
    from rsl_rl.modules.normalization import EmpiricalNormalization
    torch.set_num_threads(1)
    state=torch.load(HERE.parents[1]/'policies'/'rocky-770.pt',weights_only=True,map_location='cpu')['actor_state_dict']
    norm=EmpiricalNormalization(78).eval()
    norm.load_state_dict({k.removeprefix('obs_normalizer.'):v for k,v in state.items() if k.startswith('obs_normalizer.')})
    actor=nn.Sequential(nn.Linear(78,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,15)).eval()
    actor.load_state_dict({k[4:]:v for k,v in state.items() if k.startswith('mlp.')})
    env=RockyWalkGrip();obs,info=env.reset(seed=4)
    with torch.inference_mode():
        for step in range(250):
            action=actor(norm(torch.from_numpy(obs['locomotion'])[None]))[0].numpy()
            obs,reward,done,truncated,info=env.step(np.r_[action,-1,-1])
            assert obs['locomotion'].shape==(78,) and np.isfinite(obs['task']).all()
            if done:break
    print('Whole robot closed-gripper check',env.data.time,env.data.qpos[:3],info,flush=True)
