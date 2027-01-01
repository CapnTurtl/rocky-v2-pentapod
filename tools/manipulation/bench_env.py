"""CPU MuJoCo grasp/pick-place bench with the real Rocky gripper meshes.

An ideal Cartesian support isolates grasp contact from whole-body balancing.
Drive gains, payload and gear transmission are provisional simulation settings.
"""
from pathlib import Path
import copy
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from mjlab.utils.spaces import Box

HERE=Path(__file__).resolve().parent

def build_model():
    # Reuse the verified axle geometry without running its viewer or test loop.
    source=HERE/'gripper_builder_source.py'
    ns={'__file__':str(source)}
    exec(compile(source.read_text().split("if '--test' in sys.argv:")[0],str(source),'exec'),ns)
    original=ns['root']
    root=ET.Element('mujoco',model='rocky_grasp_bench')
    root.append(copy.deepcopy(original.find('compiler')))
    ET.SubElement(root,'option',timestep='.001',integrator='implicitfast',cone='elliptic',impratio='10',iterations='60')
    root.append(copy.deepcopy(original.find('asset')))
    world=ET.SubElement(root,'worldbody')
    ET.SubElement(world,'light',pos='0 -1 2',dir='0 .4 -1',directional='true')
    ET.SubElement(world,'geom',name='floor',type='plane',size='2 2 .1',rgba='.23 .28 .33 1',contype='128',conaffinity='258')
    ET.SubElement(world,'geom',name='table',type='box',pos='.06 .02 .025',size='.32 .25 .025',rgba='.34 .40 .43 1',contype='128',conaffinity='258',friction='.8 .005 .0001')
    ET.SubElement(world,'site',name='place_target',type='cylinder',pos='.14 .06 .051',size='.033 .001',rgba='.15 .8 .5 .6')
    wrist=copy.deepcopy(original.find('.//body[@name="Wrist2"]'))
    worm=wrist.find('./body[@name="Worm2"]')
    q=np.fromstring(worm.get('quat'),sep=' ')
    R=np.zeros(9);mj.mju_quat2Mat(R,q);R=R.reshape(3,3).T
    quat=np.zeros(4);mj.mju_mat2Quat(quat,R.ravel())
    origin=np.array([0.,0.,.22])-R@np.fromstring(worm.get('pos'),sep=' ')
    wrist.set('pos',' '.join(map(str,origin)))
    wrist.set('quat',' '.join(map(str,quat)))
    for i in range(3):
        axis=R.T@np.eye(3)[i]
        ET.SubElement(wrist,'joint',name=f'carriage{i}',type='slide',axis=' '.join(map(str,axis)),range='-.25 .25',limited='true',armature='.02',damping='2')
    world.append(wrist)
    item=ET.SubElement(world,'body',name='object',pos='0 0 .075')
    ET.SubElement(item,'freejoint',name='object_free')
    ET.SubElement(item,'geom',name='object',type='sphere',size='.025',mass='.05',rgba='.92 .48 .15 1',contype='256',conaffinity='130',friction='.8 .005 .0001',condim='4')
    eq=ET.SubElement(root,'equality')
    for e in original.find('equality'):
        if e.get('joint1','').startswith('Claw2'):eq.append(copy.deepcopy(e))
    act=ET.SubElement(root,'actuator')
    for i in range(3):
        ET.SubElement(act,'position',name=f'carriage{i}',joint=f'carriage{i}',kp='600',kv='35',ctrlrange='-.25 .25',forcerange='-100 100')
    act.append(copy.deepcopy(original.find('actuator/position[@name="gripper2"]')))
    model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    return model

class RockyGraspBench:
    metadata={'render_modes':['rgb_array'],'render_fps':50}
    def __init__(self,task='pick_place',render_mode=None):
        if task not in ['grasp','pick_place']:raise ValueError(task)
        self.task=task;self.render_mode=render_mode
        self.model=build_model();self.data=mj.MjData(self.model)
        self.action_space=Box(shape=(4,),low=-1.,high=1.,dtype='float32')
        self.observation_space=Box(shape=(26,),low=-np.inf,high=np.inf,dtype='float32')
        self.np_random=np.random.default_rng()
        self.object_q=self.model.joint('object_free').qposadr[0]
        self.object_v=self.model.joint('object_free').dofadr[0]
        self.object_gid=self.model.geom('object').id
        self.finger_ids=[self.model.geom(f'Claw2_{j}_col').id for j in [1,2,3]]
        self.drive_q=[self.model.joint(f'Claw2_{j}_drive').qposadr[0] for j in [1,2,3]]
        self.play_q=[self.model.joint(f'Claw2_{j}_play').qposadr[0] for j in [1,2,3]]
        self.target=np.array([.14,.06,.075]);self.renderer=None
        self.command=np.array([0.,0.,0.,np.radians(60)])
        self.contact=np.zeros(3);self.steps=0;self.lifted=False;self.success_frames=0

    def reset(self,*,seed=None,options=None):
        if seed is not None:self.np_random=np.random.default_rng(seed)
        mj.mj_resetData(self.model,self.data)
        self.data.qpos[self.object_q:self.object_q+2]=self.np_random.uniform(-.012,.012,2)
        self.data.qpos[self.drive_q]=np.radians(60)
        self.command=np.array([0.,0.,0.,np.radians(60)])
        self.data.ctrl[:]=self.command
        self.steps=0;self.lifted=False;self.success_frames=0
        mj.mj_forward(self.model,self.data)
        return self._obs(),self._info()

    def _contacts(self):
        self.contact.fill(0)
        for c in self.data.contact:
            if self.object_gid not in c.geom or c.dist>.0005:continue
            for i,gid in enumerate(self.finger_ids):
                if gid in c.geom:self.contact[i]=1

    def _obs(self):
        self._contacts()
        obj=self.data.qpos[self.object_q:self.object_q+3]
        palm=self.data.body('Worm2').xpos
        return np.concatenate([palm,obj-palm,self.target-obj,
            self.data.qvel[self.object_v:self.object_v+6],
            self.data.qpos[self.drive_q],self.data.qpos[self.play_q],
            self.contact,[float(self.lifted),self.command[3]]]).astype(np.float32)

    def _info(self):
        obj=self.data.qpos[self.object_q:self.object_q+3]
        return {'object_position':obj.copy(),'finger_contacts':self.contact.copy(),
                'lifted':self.lifted,'success':self.success_frames>=25,'task':self.task}

    def step(self,action):
        action=np.clip(np.asarray(action,dtype=float),-1,1)
        if action.shape!=(4,):raise ValueError('Expected 4 actions')
        self.command[:3]=np.clip(self.command[:3]+.002*action[:3],[-.20,-.20,-.09],[.22,.20,.15])
        self.command[3]=(action[3]+1)/2*np.radians(60)
        self.data.ctrl[:]=self.command
        mj.mj_step(self.model,self.data,nstep=20)
        mj.mj_forward(self.model,self.data)
        self.steps+=1
        obs=self._obs()
        obj=self.data.qpos[self.object_q:self.object_q+3]
        grasp=self.contact.sum()>=2
        lift=max(0.,obj[2]-.075)
        self.lifted|=bool(grasp and lift>.04)
        goal=self.data.body('Worm2').xpos-[0,0,.075]
        approach=np.exp(-np.sum((obj-goal)**2)/.003)
        reward=2*approach+self.contact.sum()+5*min(lift/.05,1)*grasp
        released=self.contact.sum()==0 and self.command[3]>np.radians(40)
        placed=np.linalg.norm(obj[:2]-self.target[:2])<.025 and abs(obj[2]-.075)<.006
        still=np.linalg.norm(self.data.qvel[self.object_v:self.object_v+6])<.08
        if self.task=='pick_place':
            reward+=3*self.lifted*np.exp(-np.sum((obj-self.target)**2)/.006)
            success=self.lifted and released and placed and still
        else:success=grasp and lift>.04 and still
        self.success_frames=self.success_frames+1 if success else 0
        terminated=self.success_frames>=25 or obj[2]<.015 or not np.isfinite(obs).all()
        reward+=10*(self.success_frames==25)
        return obs,float(reward),bool(terminated),self.steps>=1500,self._info()

    def render(self):
        if self.renderer is None:
            self.model.vis.global_.offwidth=960;self.model.vis.global_.offheight=720
            self.renderer=mj.Renderer(self.model,720,960)
        camera=mj.MjvCamera();camera.lookat[:]=[.05,.02,.15];camera.distance=.65;camera.azimuth=75;camera.elevation=-25
        option=mj.MjvOption();option.geomgroup[:]=[1,1,0,0,0,0]
        option.sitegroup[:]=[1,0,0,0,0,0]
        self.renderer.update_scene(self.data,camera=camera,scene_option=option)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:self.renderer.close();self.renderer=None

if __name__=='__main__':
    env=RockyGraspBench()
    obs,info=env.reset(seed=4)
    print('Observation',obs.shape,'model',env.model.nq,env.model.nu,flush=True)
    assert obs.shape==env.observation_space.shape and np.isfinite(obs).all()
    for _ in range(100):obs,reward,done,truncated,info=env.step([0,0,0,1])
    print('Settled',info,flush=True)
    from PIL import Image
    Image.fromarray(env.render()).save(HERE/'bench_preview.png')
    env.close()
