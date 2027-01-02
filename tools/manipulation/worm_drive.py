"""Reduced worm/wheel contact model. Dimensions in SI, angles in radians."""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
import math


@dataclass(frozen=True)
class WormDrive:
    teeth: int = 15
    starts: int = 1
    torque: float = .035
    efficiency: float = .55
    drag: float = .003
    speed: float = 32.0
    play_mm: float = 5.0

    @property
    def ratio(self):
        return self.teeth / self.starts

    def install(self, root, source, actuators):
        tendons = ET.SubElement(root, 'tendon')
        for group in (2, 3):
            hub = root.find(f'.//body[@name="Worm{group}"]')
            shaft = f'shaft{group}'
            rotor = ET.SubElement(hub, 'body', name=shaft)
            # The CAD fingers pivot on the housing, independently of shaft rotation.
            for node in list(hub):
                if node.tag in ('geom', 'inertial'):
                    hub.remove(node)
                    rotor.append(node)
            ET.SubElement(rotor, 'joint', name=shaft, type='hinge', axis='0 0 1',
                          limited='false', armature='0.000002', frictionloss=str(self.drag),
                          damping=str(self.torque*self.efficiency/self.speed))
            for index in range(1, 4):
                name = f'Claw{group}_{index}'
                finger = root.find(f'.//body[@name="{name}"]')
                original = source.find(f'.//body[@name="{name}"]')
                finger.append(original.find('joint'))
                # Contact at either flank after taking up the measured free travel.
                old_gap = float(original.findall('joint')[1].get('range').split()[1])
                gap = math.asin(math.sin(old_gap)*self.play_mm/5)
                mesh = ET.SubElement(tendons, 'fixed', name=name+'_mesh',
                                     limited='true', range=f'{-gap} {gap}',
                                     solreflimit='.003 1', solimplimit='.99 .999 .001')
                ET.SubElement(mesh, 'joint', joint=name+'_drive', coef='1')
                ET.SubElement(mesh, 'joint', joint=shaft, coef=str(-1/self.ratio))
            # Position target in wheel radians. All fingers share the torque budget.
            limit = self.torque*self.efficiency*self.ratio
            ET.SubElement(actuators, 'position', name=f'gripper{group}', joint=shaft,
                          gear=str(1/self.ratio), kp='1.5', kv='.04',
                          ctrlrange='0 1.0471975512', forcerange=f'{-limit} {limit}')
