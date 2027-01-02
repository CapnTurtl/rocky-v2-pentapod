"""Count separated tip arcs at the 17 mm outer radius in the Rocky CAD export."""
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
meshes = here.parents[1] / 'src/mjlab/asset_zoo/robots/rocky_v2/xmls/_fixed_vis'
for name, hinge in json.loads((here / 'gripper_mesh_axes.json').read_text()).items():
    with (meshes / f'{name}.obj').open() as mesh:
        vertices = np.array([line.split()[1:4] for line in mesh if line.startswith('v ')], float)
    axis = np.array(hinge['axis'])
    x = np.cross(axis, [1, 0, 0])
    x /= np.linalg.norm(x)
    plane = np.stack((x, np.cross(axis, x)))
    xy = (vertices - hinge['pivot']) @ plane.T
    tips = xy[np.abs(np.linalg.norm(xy, axis=1) - .017) < .000003]
    angles = np.unique(np.arctan2(tips[:, 1], tips[:, 0]))
    gaps = np.diff(np.r_[angles, angles[0] + 2*np.pi])
    # Each tip spans ~3 degrees. Adjacent arcs are separated by ~21 degrees.
    count = np.count_nonzero(gaps > np.radians(10))
    print(name, count, 'teeth')
    assert count == 15
