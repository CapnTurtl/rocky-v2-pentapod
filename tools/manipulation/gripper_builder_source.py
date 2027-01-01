"""Supported gripper motion preview. Drive ratio and travel are provisional."""
from pathlib import Path
import ast
import sys
import time
import json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
import mujoco.viewer

from mjlab.asset_zoo.robots.rocky_v2 import rocky_v2_constants
asset = Path(rocky_v2_constants.__file__).resolve().parent
xml = asset/'xmls/rocky.xml'
original = mj.MjModel.from_xml_path(str(xml))
pose = mj.MjData(original)
home = next(ast.literal_eval(n.value) for n in ast.parse((asset/'rocky_v2_constants.py').read_text(encoding='utf-8-sig')).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_HOME_DEG' for t in n.targets))
pose.qpos[:3] = [0,0,.42]
pose.qpos[3:7] = [1,0,0,0]
for name, angle in home.items():
    pose.qpos[original.joint(name).qposadr] = np.radians(angle)
mj.mj_forward(original,pose)
root = ET.parse(xml).getroot()
root.find('compiler').set('meshdir',str(xml.parent/'meshes'))
root.find('option').set('timestep','.001')
root.find('option').set('iterations','60')
# Freeze the walking joints at their neutral pose with the chassis supported.
for element in root.findall('.//body'):
    bid=original.body(element.get('name')).id
    parent=original.body_parentid[bid]
    R=pose.xmat[parent].reshape(3,3)
    position=R.T@(pose.xpos[bid]-pose.xpos[parent])
    rotation=R.T@pose.xmat[bid].reshape(3,3)
    quat=np.zeros(4)
    mj.mju_mat2Quat(quat,rotation.ravel())
    element.set('pos',' '.join(map(str,position)))
    element.set('quat',' '.join(map(str,quat)))
    for joint in list(element):
        if joint.tag in ['joint','freejoint']: element.remove(joint)
eq=ET.SubElement(root,'equality')
act=ET.SubElement(root,'actuator')
fingers=[]
hinges=json.loads(Path(__file__).with_name('gripper_mesh_axes.json').read_text())
for group in [2,3]:
    names=[f'Claw{group}_{j}' for j in [1,2,3]]
    tips=np.array([pose.site(n+'_tip').xpos.copy() for n in names])
    center=tips.mean(0)
    for i,name in enumerate(names):
        bid=original.body(name).id
        local_axis=np.array(hinges[name]['axis'])
        pivot=np.array(hinges[name]['pivot'])
        R=pose.xmat[bid].reshape(3,3)
        axis=R@local_axis
        world_pivot=pose.xpos[bid]+R@pivot
        velocity=np.cross(axis,tips[i]-world_pivot)
        sign=1 if velocity@(tips[i]-center)>0 else -1
        lever=np.linalg.norm(np.cross(local_axis,original.site(name+'_tip').pos-pivot))
        half=float(np.arcsin(.005/(2*lever)))
        axis_text=' '.join(map(str,sign*local_axis))
        pivot_text=' '.join(map(str,pivot))
        body=root.find(f'.//body[@name="{name}"]')
        ET.SubElement(body,'joint',name=name+'_drive',type='hinge',pos=pivot_text,axis=axis_text,range='-.01 1.0471975512',armature='.00002',damping='.005',frictionloss='0')
        ET.SubElement(body,'joint',name=name+'_play',type='hinge',pos=pivot_text,axis=axis_text,range=f'{-half} {half}',armature='.000001',damping='.001',frictionloss='0',solreflimit='.004 1',solimplimit='.99 .999 .0001 .5 2')
        if i:
            ET.SubElement(eq,'joint',joint1=name+'_drive',joint2=names[0]+'_drive',polycoef='0 1 0 0 0',solref='.004 1')
        fingers.append(name)
        print(name,'opening sign',sign,flush=True)
    ET.SubElement(act,'position',name=f'gripper{group}',joint=names[0]+'_drive',kp='1.5',kv='.04',ctrlrange='0 1.0471975512',forcerange='-.3 .3')
world=root.find('worldbody')
ET.SubElement(world,'geom',name='support',type='cylinder',pos='0 0 .205',size='.025 .205',rgba='.22 .25 .29 1',contype='0',conaffinity='0',group='1')
m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
d=mj.MjData(m)
m.vis.global_.fovy=38
m.vis.quality.shadowsize=2048
m.mat_reflectance[:]=0
m.mat_texrepeat[:]=2.5
for i in range(m.ngeom):
    name=m.geom(i).name
    if name.endswith('_vis'):
        m.geom_rgba[i,:3]=[.1,.36,.53] if name.startswith('Wrist') else [.19,.22,.26] if name.startswith('Claw') else [.60,.63,.67]
drive=[m.joint(n+'_drive').qposadr[0] for n in fingers]
play=[m.joint(n+'_play').qposadr[0] for n in fingers]
automatic=True
opened=False
paused=False
selection=0
camera_mode=0
def key(code):
    global automatic,opened,paused,selection,camera_mode
    if code==32:paused=not paused
    if code==65:automatic=True
    if code in [79,67]:automatic=False;opened=code==79
    if code in [49,50,51]:camera_mode=code-49
    if code in [66,76,82]:selection={66:0,76:1,82:2}[code]
def step():
    phase=d.time%8
    aperture=(.5-.5*np.cos(np.pi*np.clip((phase-1)/2,0,1))) if phase<4 else (.5+.5*np.cos(np.pi*np.clip((phase-5)/2,0,1)))
    target=np.radians(60)*(aperture if automatic else float(opened))
    d.ctrl[:]=[target if selection in [0,1] else 0,target if selection in [0,2] else 0]
    mj.mj_step(m,d,nstep=10)
    mj.mj_forward(m,d)

if '--test' in sys.argv:
    distances={}
    peak=0
    for frame in range(850):
        step()
        assert np.isfinite(d.qpos).all()
        peak=max(peak,float(np.max(np.abs(d.qpos[drive]))))
        if frame in [90,390,790]:
            result=[]
            for group in [2,3]:
                tips=np.array([d.site(f'Claw{group}_{i}_tip').xpos.copy() for i in [1,2,3]])
                result.append(float(np.mean([np.linalg.norm(tips[i]-tips[j]) for i,j in [(0,1),(1,2),(2,0)]]))*1000)
            distances[frame]=result
            np.save(Path(__file__).with_name(f'gripper_pose_{frame}.npy'),d.qpos)
    print('Mean fingertip separation mm',distances,'max drive deg',np.degrees(peak),flush=True)
    assert all(a>b+20 for a,b in zip(distances[390],distances[90]))
    mj.mj_saveModel(m,str(Path(__file__).with_name('gripper_preview.mjb')),None)
    sys.exit()

with mj.viewer.launch_passive(m,d,key_callback=key,show_left_ui=False,show_right_ui=False) as viewer:
    viewer.opt.geomgroup[:]=[1,1,0,0,0,0]
    viewer.opt.sitegroup[:]=0
    deadline=time.perf_counter()
    lastcamera=None
    print('Gripper preview running. O open, C close, A cycle, 1/2 closeup, 3 full robot.',flush=True)
    while viewer.is_running():
        with viewer.lock():
            if not paused:step()
            if lastcamera!=camera_mode:
                viewer.cam.azimuth=70 if camera_mode!=1 else 120
                viewer.cam.elevation=-12
                if camera_mode<2:
                    tips=np.array([d.site(f'Claw{camera_mode+2}_{i}_tip').xpos for i in [1,2,3]])
                    viewer.cam.lookat[:]=tips.mean(0)+[0,0,.055]
                    viewer.cam.distance=.39
                else:
                    viewer.cam.lookat[:]=[0,0,.29]
                    viewer.cam.distance=1.25
                lastcamera=camera_mode
        viewer.set_texts((None,None,'Gripper preview | 60-degree opening | 5 mm play\nO Open   C Close   A Cycle   Space Pause\n1/2 Close-up   3 Robot   B Both   L Gripper 2   R Gripper 3',''))
        viewer.sync()
        deadline+=.01
        if time.perf_counter()-deadline>.1:deadline=time.perf_counter()
        time.sleep(max(0,deadline-time.perf_counter()))
