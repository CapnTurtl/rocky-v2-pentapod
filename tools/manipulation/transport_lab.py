"""Interactive transport sandbox. Run with --check for sensor and placement checks."""
import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from walk_grip_env_rl import RockyWalkGrip
from worm_drive import WormDrive

ANGLE = np.radians(-37)
RIGHT = np.array([-np.cos(ANGLE), -np.sin(ANGLE), 0.])
FORWARD = np.array([np.sin(ANGLE), -np.cos(ANGLE), 0.])
LABELS = ['Rigid cube', 'Soft pad', 'Slippery cylinder', 'Tiny ball',
          'Large two-handle tray', 'Two-hand bar']
HEIGHT = [.025, .03, .03, .009, .012, .018]
GOALS = [(-.24,.58),(.23,.62),(0,.71)]
RACK = [(-.33,.87),(-.12,.87),(.12,.87),(.33,.87),(0,1.18),(0,1.44)]
COLORS = ['.98 .39 .09 1','.74 .29 .67 1','.07 .65 .92 1',
          '1 .78 .04 1','.19 .42 .65 1','.68 .34 .14 1']


def xyz(x, y, z=0):
    return RIGHT*x + FORWARD*y + [0,0,z]


def vec(v):
    return ' '.join(map(str,v))


def build(root,knobs=False,tip=False,prop=None):
    ET.SubElement(root,'size',memory='3M')
    world = root.find('worldbody')
    world.remove(world.find('site[@name="place_target"]'))
    world.remove(world.find('body[@name="object"]'))
    world.find('geom[@name="floor"]').set('material','grid')
    # Only physical props collide. Markings are visible in both camera streams.
    def mark(name, x, y, sx, sy, color):
        ET.SubElement(world,'geom',name=name,type='box',size=vec([sx,sy,.0002]),
                      pos=vec(xyz(x,y,.0003)),euler=vec([0,0,ANGLE]),rgba=color,
                      contype='0',conaffinity='0',group='1')
    for zone, color in [('pick','1 .63 .12 1'),('drop','.14 .92 .53 1')]:
        for sign in (-1,1):
            mark(zone+str(sign)+'x',sign*.28,0,.004,.105,color)
            mark(zone+str(sign)+'y',0,sign*.105,.284,.004,color)
    for i in range(6):
        name = 'object' if i==0 else f'prop{i}'
        body = ET.SubElement(world,'body',name=name,pos=vec(xyz(*RACK[i],HEIGHT[i])),
                             euler=vec([0,0,ANGLE]))
        ET.SubElement(body,'freejoint',name=name+'_free')
        def part(kind,size,grams,offset=(0,0,0),parent=body,color=None,tag=None):
            g=ET.SubElement(parent,'geom',type=kind,size=vec(size),mass=str(grams/1000),
                            pos=vec(offset),rgba=color or COLORS[i],contype='256',
                            conaffinity='511',condim='6',priority='2',
                            friction='.12 .001 .0002' if i==2 else '.85 .004 .001')
            if tag:
                g.set('name',tag)
        if i==0:
            if prop and prop[0]=='flange':
                _,(w,h),grams=prop
                part('cylinder',[.010,h],grams*.6,tag='object')
                part('cylinder',[w,.006],grams*.4,offset=(0,0,h+.006))
            elif prop and prop[0]=='ledge':
                _,(w,depth,h),grams=prop
                part('box',[w-.06,depth,h],grams*.6,tag='object')
                part('box',[w,depth,.006],grams*.4,offset=(0,0,h+.006))
            else:
                part(*(prop or ('box',[.017,.021,.047] if tip else [.025]*3,50)),tag='object')
        elif i==1:
            part('box',[.016,.016,.03],26)
            for axis in range(2):
                for sign in (-1,1):
                    direction = np.eye(3)[axis]*sign
                    pad=ET.SubElement(body,'body',pos=vec(direction*.023))
                    ET.SubElement(pad,'joint',type='slide',axis=vec(direction),
                                  range='-.006 0',stiffness='350',damping='1.5')
                    dims=[.016,.016,.028]
                    dims[axis]=.007
                    part('box',dims,6,parent=pad,color='.94 .47 .78 1')
        elif i==2:
            part('cylinder',[.023,.03],60)
        elif i==3:
            part('sphere',[.009],6)
        else:
            if i==4:
                part('box',[.226,.075,.012],100)
            else:
                part('capsule',[.018,.193],65)
                body.find('geom').set('euler','0 1.570796327 0')
                body.find('geom').set('pos','0 0 0')
            for j,sign in enumerate((-1,1)):
                part('sphere' if knobs and i==5 else 'cylinder',[.025] if knobs and i==5 else [.018,.035],20,(sign*.202,0,.04),
                     color='.99 .62 .12 1',tag=f'handle{i}_{j}')


class Lab:
    def __init__(self,knobs=False,tip=False,prop=None):
        self.robot=RockyWalkGrip(drive=WormDrive(),camera=True,setup_scene=lambda root:build(root,knobs,tip,prop))
        self.m,self.d=self.robot.model,self.robot.data
        self.m.mat_reflectance[:]=0
        self.m.vis.map.znear=.001
        self.m.vis.global_.offwidth=960
        self.m.vis.global_.offheight=720
        self.opt=mj.MjvOption()
        self.opt.geomgroup[:]=[1,1,0,0,0,0]
        self.opt.sitegroup[:]=0
        self.index=0
        self.zone=0
        self.reset()

    def reset(self):
        m,d=self.m,self.d
        mj.mj_resetData(m,d)
        d.qpos[:7]=[0,0,.29,1,0,0,0]
        d.qpos[self.robot.q]=self.robot.neutral
        d.ctrl[:15]=self.robot.neutral
        self.name='object' if self.index==0 else f'prop{self.index}'
        self.obj=m.body(self.name).id
        self.origin=xyz(0,.39,HEIGHT[self.index])
        self.target=xyz(*GOALS[self.zone],HEIGHT[self.index])
        d.joint(self.name+'_free').qpos[:3]=self.origin
        for zone,center in [('pick',self.origin),('drop',self.target)]:
            width=.28 if self.index>=4 else .069
            length=.095 if self.index>=4 else .069
            for sign in (-1,1):
                for axis in ('x','y'):
                    g=m.geom(zone+str(sign)+axis)
                    offset=xyz(sign*width,0) if axis=='x' else xyz(0,sign*length)
                    g.pos[:2]=(center+offset)[:2]
                    g.size[:2]=[.003,length] if axis=='x' else [width+.003,.003]
        mj.mj_forward(m,d)
        self.lifted=False
        self.delivered=False
        self.hold=0
        self.settled=0
        self.success=False
        self.frames=0

    def feedback(self):
        d=self.d
        return dict(position=d.actuator_length.copy(),velocity=d.actuator_velocity.copy(),
                    effort=d.actuator_force.copy(),shaft_rad=np.array(
                        [d.joint(f'shaft{i}').qpos[0] for i in (2,3)]))

    def observe(self,renderer):
        obs=self.feedback()
        renderer.update_scene(self.d,camera='a075v_rgb',scene_option=self.opt)
        obs['rgb']=renderer.render().copy()
        renderer.update_scene(self.d,camera='a075v_depth',scene_option=self.opt)
        renderer.enable_depth_rendering()
        depth=renderer.render().copy()
        renderer.disable_depth_rendering()
        depth[(depth<.15)|(depth>1.5)]=0
        obs['depth_m']=depth
        return obs

    def advance(self,targets):
        m,d=self.m,self.d
        targets=np.asarray(targets)
        if targets.shape!=(17,) or not np.isfinite(targets).all():
            raise ValueError('Expected 17 finite targets in radians')
        limits=m.jnt_range[m.actuator_trnid[:15,0]]
        d.ctrl[:15]=np.clip(targets[:15],limits[:,0],limits[:,1])
        d.ctrl[15:]=np.clip(targets[15:],0,np.pi/3)
        mj.mj_step(m,d,nstep=20)
        mj.mj_forward(m,d)
        self.frames+=1
        # Privileged physics state is confined to scoring.
        fingers=[set(),set()]
        handles=[set(),set()]
        floor=False
        for contact in d.contact:
            if contact.efc_address<0 or d.efc_force[contact.efc_address]<.001:
                continue
            for a,b in (contact.geom,contact.geom[::-1]):
                if m.body_rootid[m.geom_bodyid[a]]!=self.obj:
                    continue
                floor |= m.geom(b).name=='floor'
                if b in self.robot.finger_gids:
                    hand=self.robot.finger_gids.index(b)//3
                    fingers[hand].add(b)
                    if m.geom(a).name.startswith('handle'):
                        handles[hand].add(a)
        self.on_floor=floor
        self.finger_contacts=fingers
        grasp=max(map(len,fingers))>=2
        if self.index>=4:
            grasp=all(handles) and len(handles[0]|handles[1])==2
        position=d.xpos[self.obj]
        height=position[2]-self.origin[2]
        near=np.linalg.norm(position[:2]-self.target[:2])<.04
        self.hold=self.hold+1 if grasp and height>.025 and not floor else 0
        self.lifted |= self.hold>=5
        if not self.delivered and not grasp:
            self.lifted=False
        self.delivered |= self.lifted and grasp and near and not floor
        if self.index>=4:
            # Both handles must end inside the marked footprint.
            for j in (0,1):
                offset=d.geom(f'handle{self.index}_{j}').xpos-self.target
                near &= abs(offset@RIGHT)<.26 and abs(offset@FORWARD)<.07
        speed=np.linalg.norm(d.joint(self.name+'_free').qvel)
        stable=self.delivered and floor and near and not any(fingers) and speed<.04
        self.settled=self.settled+1 if stable else 0
        self.success=self.settled>=25
        return self.success


def camera():
    cam=mj.MjvCamera()
    cam.lookat[:]=xyz(0,.59,.1)
    cam.distance=2.45
    cam.azimuth=53
    cam.elevation=-46
    return cam


def check(lab):
    with mj.Renderer(lab.m,720,960) as scene, mj.Renderer(lab.m,240,320) as sensor:
        for case in range(18):
            i=case//3
            lab.index=i
            lab.zone=case%3
            lab.reset()
            for _ in range(35):
                assert not lab.advance(lab.d.ctrl.copy())
            obs=lab.observe(sensor)
            assert obs['rgb'].shape==(240,320,3) and np.any(obs['depth_m'])
            assert np.isfinite(lab.d.qpos).all() and not any(w.number for w in lab.d.warning)
            print(LABELS[i],lab.d.xpos[lab.obj],flush=True)
            if i==4 and lab.zone==1:
                scene.update_scene(lab.d,camera=camera(),scene_option=lab.opt)
                Image.fromarray(scene.render()).save('../../../transport.png')
                Image.fromarray(obs['rgb']).save('../../../transport_camera.png')


def view(lab):
    import mujoco.viewer
    keys=[]
    paused=False
    with mujoco.viewer.launch_passive(lab.m,lab.d,key_callback=keys.append,
            show_left_ui=False,show_right_ui=False) as window:
        with window.lock():
            mj.mjv_defaultCamera(window.cam)
            cam=camera()
            window.cam.lookat[:]=cam.lookat
            window.cam.distance=cam.distance
            window.cam.azimuth=cam.azimuth
            window.cam.elevation=cam.elevation
            window.opt.geomgroup[:]=lab.opt.geomgroup
            window.opt.sitegroup[:]=0
        mode=0
        while window.is_running():
            start=time.perf_counter()
            with window.lock():
                while keys:
                    key=keys.pop(0)
                    if key==32:paused=not paused
                    if key==67:
                        mode=(mode+1)%3
                        window.cam.type=mj.mjtCamera.mjCAMERA_FIXED if mode else mj.mjtCamera.mjCAMERA_FREE
                        if mode:window.cam.fixedcamid=lab.m.camera(['','a075v_rgb','a075v_depth'][mode]).id
                    if 49<=key<=54 or key in (71,82):
                        if 49<=key<=54:lab.index=key-49
                        if key==71:lab.zone=(lab.zone+1)%3
                        lab.reset()
                if not paused:lab.advance(lab.d.ctrl.copy())
            status='Both handles required' if lab.index>=4 else 'Single gripper'
            window.set_texts((None,None,f'{lab.index+1}  {LABELS[lab.index]}    |    {status}    |    Goal {lab.zone+1}\n1-6 Object    G Goal    C Camera    R Reset    Space Pause',''))
            window.sync()
            time.sleep(max(0,.02-(time.perf_counter()-start)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    lab=Lab()
    if args.check:check(lab)
    else:
        lab.index=4
        lab.reset()
        view(lab)
