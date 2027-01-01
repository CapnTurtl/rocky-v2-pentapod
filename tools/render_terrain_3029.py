"""Five simultaneous terrain views, two independent policy rollouts per view."""
from pathlib import Path
import sys
import json
import subprocess
import numpy as np
import mujoco as mj
import torch
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

HERE=Path(__file__).resolve().parent
REPO=HERE.parent
sys.argv=[str(HERE/'view_endless.py'),str(REPO/'policies/rocky-terrain-3029.pt')]
ns={'__file__':str(HERE/'view_endless.py')}
exec(compile((HERE/'view_endless.py').read_text().split('paused=False')[0],str(HERE/'view_endless.py'),'exec'),ns)
m=ns['m'];cfg=ns['cfg'];base=ns['base'];neutral=ns['neutral'];scale=ns['scale']
net=ns['net'];norm=ns['norm'];clock=ns['encode_clock'];speed=ns['SPEED']
states=[]
for lane in range(5):
    for copy in range(2):
        d=mj.MjData(m);mj.mj_resetDataKeyframe(m,d,m.key('init_state').id)
        d.qpos[0]=copy*.9;d.qpos[1]=lane*8+(copy-.5)*.75
        d.qpos[2]+=[0,.05,.5*np.tan(np.radians(8)),.05,.05][lane]
        d.ctrl[:]=neutral;mj.mj_forward(m,d)
        states.append(d)
previous=np.zeros((10,15));peaks=np.zeros(10)
start=np.array([d.qpos[:3].copy() for d in states])
m.vis.global_.offwidth=640;m.vis.global_.offheight=480
renderer=mj.Renderer(m,480,640)
option=mj.MjvOption();option.geomgroup[:]=[1,1,0,0,0,0];option.sitegroup[:]=0
camera=mj.MjvCamera();camera.azimuth=105;camera.elevation=-35;camera.distance=2.65
font_path=Path('C:/Windows/Fonts/segoeui.ttf')
font=ImageFont.truetype(str(font_path),26) if font_path.exists() else ImageFont.load_default()
small=ImageFont.truetype(str(font_path),22) if font_path.exists() else font
out=REPO/'media/rocky-v2-terrain-3029.mp4'
writer=imageio_ffmpeg.write_frames(str(out),(1920,1080),fps=50,codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',quality=8,macro_block_size=1,ffmpeg_log_level='error')
writer.send(None)
labels=['Flat','Mats · 5 cm','Ramp · 8°','Ridges · 5 cm','Waves']
with torch.inference_mode():
    for step in range(550):
        batch=[]
        for j,d in enumerate(states):
            R=d.xmat[base].reshape(3,3)
            batch.append(np.r_[R.T@d.qvel[:3],d.qvel[3:6],-R[2],d.qpos[7:]-neutral,d.qvel[6:],previous[j],[speed,0,0]])
        obs=torch.cat((torch.tensor(np.array(batch),dtype=torch.float32),clock(torch.full((10,),step))),dim=1)
        previous[:]=net(norm(obs)).numpy()
        for j,d in enumerate(states):
            d.ctrl[:]=neutral+scale*previous[j]
            mj.mj_step(m,d,nstep=cfg.decimation);mj.mj_forward(m,d)
            assert np.isfinite(d.qpos).all()
            peaks[j]=max(peaks[j],float(np.degrees(np.arccos(np.clip(d.xmat[base,8],-1,1)))))
        if step<50:continue
        canvas=Image.new('RGB',(1920,1080),(17,23,29));draw=ImageDraw.Draw(canvas)
        draw.text((24,15),'Rocky V2 | checkpoint 3029 | 10 robots | 1x speed',font=font,fill='white')
        for lane in range(5):
            a,b=states[lane*2:lane*2+2]
            camera.lookat[:]=np.mean([a.qpos[:3],b.qpos[:3]],axis=0)+[.10,0,-.10]
            renderer.update_scene(a,camera=camera,scene_option=option)
            mj.mjv_addGeoms(m,b,option,mj.MjvPerturb(),mj.mjtCatBit.mjCAT_DYNAMIC,renderer.scene)
            frame=Image.fromarray(renderer.render())
            x=(lane%3)*640;y=60+(lane//3)*510
            canvas.paste(frame,(x,y+30));draw.text((x+16,y+1),labels[lane],font=small,fill='white')
        draw.text((1320,660),'Five terrains, simultaneously',font=font,fill='white')
        draw.text((1320,715),'Two independent robots per view',font=small,fill=(190,201,212))
        draw.text((1320,755),'Saved PPO policy · MuJoCo',font=small,fill=(190,201,212))
        draw.text((1320,795),'10 seconds · 50 fps',font=small,fill=(190,201,212))
        writer.send(np.asarray(canvas))
        if step==299:canvas.save(REPO/'media/rocky-v2-terrain-3029.jpg',quality=95)
        if step%100==99:print('Rendered',step-49,'/ 500 frames',flush=True)
writer.close();renderer.close()
result={'checkpoint':3029,'fps':50,'frames':500,'seconds':10,'warmup_seconds':1,'robots':10,'layout':'five simultaneous views, two independent simulations per terrain','peak_tilt_deg':peaks.tolist(),'displacement_m':[(d.qpos[:3]-p).tolist() for d,p in zip(states,start)]}
(REPO/'results/terrain3029_video.json').write_text(json.dumps(result,indent=2))
print('Saved',out,flush=True)

