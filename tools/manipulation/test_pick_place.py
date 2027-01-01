"""Scripted contact check for the bench. This is not a trained grasp policy."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from bench_env import RockyGraspBench

root=Path(__file__).resolve().parent
env=RockyGraspBench()
env.reset(seed=4)
obj=env.data.qpos[env.object_q:env.object_q+3].copy()
records=[]
stages=[('above',[*obj[:2],.22],1,60),('lower',[*obj[:2],.15],1,90),
        ('grip',[*obj[:2],.15],-1,120),('lift',[*obj[:2],.25],-1,120),
        ('transfer',[.14,.06,.25],-1,140),('lower_target',[.14,.06,.15],-1,120),
        ('release',[.14,.06,.15],1,120),('withdraw',[.14,.06,.25],1,100)]
any_success=False
for name,goal,aperture,steps in stages:
    contact_frames=0
    for _ in range(steps):
        current=np.array([0,0,.22])+env.command[:3]
        command=np.r_[np.clip((np.array(goal)-current)/.002,-1,1),aperture]
        obs,reward,done,truncated,info=env.step(command)
        assert np.isfinite(obs).all()
        contact_frames+=int(info['finger_contacts'].sum()>=2)
        any_success|=info['success']
    record={'stage':name,'object':info['object_position'].tolist(),
            'contacts':info['finger_contacts'].tolist(),'grasp_frames':contact_frames,
            'lifted':bool(info['lifted']),'success':bool(info['success'])}
    records.append(record)
    print(record,flush=True)
    Image.fromarray(env.render()).save(root/f'bench_{name}.png')
(root/'bench_test.json').write_text(json.dumps({'success':bool(any_success),'stages':records},indent=2))
env.close()
