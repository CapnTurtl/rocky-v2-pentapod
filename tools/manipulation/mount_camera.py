"""Generate a fixed optical frame in the original CAD frame and a MuJoCo preview."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

here = Path(__file__).resolve().parent
xml = here.parents[1]/'src/mjlab/asset_zoo/robots/rocky_v2/xmls/rocky.xml'
source = Path.home()/'Downloads/robot_pentapod_urdf/robot_pentapod.urdf'
root = ET.parse(xml).getroot()
base = root.find('.//body[@name="Base_Link"]')
visual = base.find('geom')
R = np.empty(9)
mj.mju_quat2Mat(R, np.fromstring(visual.get('quat'),sep=' '))
R = R.reshape(3,3)
shift = np.fromstring(visual.get('pos'),sep=' ')
import sys
angle = np.radians(73 if '--grasp' in sys.argv else 27)
s,c = np.sin(angle),np.cos(angle)
optical = np.array([[-1,0,0],[0,s,-c],[0,-c,-s]])
yaw = np.radians(-37)
turn = np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
optical = turn @ optical
pos = turn @ np.array([0,-.104,.165])
def vec(x):
    return ' '.join(f'{f:.10g}' for f in x)
def rpy(M):
    return vec([np.arctan2(M[2,1],M[2,2]),np.arcsin(-M[2,0]),np.arctan2(M[1,0],M[0,0])])
cam = ET.SubElement(base,'camera',name='a075v_depth',pos=vec(pos),
                    xyaxes=vec(np.r_[optical[:,0],-optical[:,1]]),fovy='55',resolution='320 240')
ET.SubElement(base,'camera',dict(cam.attrib,name='a075v_rgb',resolution='1600 1200',fovy='104.82'))
quat=np.empty(4)
mj.mju_mat2Quat(quat,optical.ravel())
ET.SubElement(base,'geom',name='a075v_shell',type='box',pos=vec(pos-.017*optical[:,2]),
              quat=vec(quat),size='.018 .018 .014',mass='0',contype='0',conaffinity='0',
              rgba='.09 .10 .12 1',group='1')
from bracket import parts
assembly=list(parts(turn,optical,pos))
for i,(kind,center,rotation,size,color) in enumerate(assembly):
    mj.mju_mat2Quat(quat,rotation.ravel())
    dimensions=np.array(size)/2 if kind=='box' else size
    ET.SubElement(base,'geom',name=f'mount_{i}',type=kind,pos=vec(center),quat=vec(quat),
                  size=vec(dimensions),mass='0',contype='0',conaffinity='0',rgba=color,group='1')
xml.with_name('rocky_camera.xml').write_text(ET.tostring(root,encoding='unicode'))
robot=ET.parse(source).getroot()
assert robot.find('link[@name="Base_Link"]').find('visual/origin').get('xyz')=='0 0 0'
for mesh in robot.iter('mesh'):
    assert (source.parent/mesh.get('filename')).is_file(),mesh.get('filename')
link=ET.SubElement(robot,'link',name='a075v_optical_frame')
shell=ET.SubElement(link,'visual')
ET.SubElement(shell,'origin',xyz='0 0 -0.017',rpy='0 0 0')
ET.SubElement(ET.SubElement(shell,'geometry'),'box',size='.036 .036 .028')
joint=ET.SubElement(robot,'joint',name='a075v_mount',type='fixed')
ET.SubElement(joint,'parent',link='Base_Link')
ET.SubElement(joint,'child',link='a075v_optical_frame')
ET.SubElement(joint,'origin',xyz=vec(R.T@(pos-shift)),rpy=rpy(R.T@optical))
ET.SubElement(ET.SubElement(shell,'material',name='camera_black'),'color',rgba='.09 .10 .12 1')
for i,(kind,center,rotation,size,color) in enumerate(assembly):
    part=ET.SubElement(link,'visual')
    ET.SubElement(part,'origin',xyz=vec(optical.T@(center-pos)),rpy=rpy(optical.T@rotation))
    dims=dict(size=vec(size)) if kind=='box' else dict(radius=str(size[0]),length=str(2*size[1]))
    ET.SubElement(ET.SubElement(part,'geometry'),kind,**dims)
    ET.SubElement(ET.SubElement(part,'material',name=f'bracket_{i}'),'color',rgba=color)
ET.indent(robot)
ET.ElementTree(robot).write(xml.parent/'robot_pentapod_camera.urdf',encoding='utf-8',xml_declaration=True)
