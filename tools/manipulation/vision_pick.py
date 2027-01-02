"""Image-based localization for the colored workcell. All distances in metres."""
import numpy as np
import mujoco as mj
from transport_lab import xyz, Lab, RIGHT, FORWARD, HEIGHT

def colors(rgb):
    r,g,b=rgb.astype(float).transpose(2,0,1)
    return [(r>1.45*g)&(g>1.4*b), (r>1.18*g)&(b>1.17*g)&(r>90),
            (b>1.18*g)&(g>1.4*r)&(g>90), (r>1.07*g)&(g>2*b)&(g>90),
            (r>1.15*g)&(g>2*b)&(g>75), (r>1.15*g)&(g>2*b)&(g>75),
            (g>1.3*r)&(g>1.13*b)&(b>50)]

def rays(lab, name, pixels, shape):
    h,w=shape
    focal=.5*h/np.tan(np.radians(lab.m.camera(name).fovy[0]/2))
    local=np.column_stack(((pixels[:,1]+.5-w/2)/focal,
                          (h/2-pixels[:,0]-.5)/focal,-np.ones(len(pixels))))
    cam=lab.d.camera(name)
    return cam.xpos.copy(),local@cam.xmat.reshape(3,3).T

def locate(lab,obs):
    masks=colors(obs['rgb'])
    depth=obs['depth_m']
    h,w=depth.shape
    results=[]
    for idx in (lab.index,6):
        mask=masks[idx]
        if idx!=6:
            r,g,b=obs["rgb"].astype(float).transpose(2,0,1)
            mask &= (b>18) if idx in (1,2) else (r>g*1.13)
            if idx>=4:mask &= (g>0.49*r)
        pixels=np.argwhere(mask)
        origin,dirs=rays(lab,'a075v_rgb',pixels,(h,w))
        z=0 if idx==6 else HEIGHT[idx]*2 if idx<4 else HEIGHT[idx]+.075
        factor=(z-origin[2])/np.minimum(dirs[:,2],-1e-6)
        hits=origin+dirs*factor[:,None]
        # Map depth pixels to matching RGB rays using each lens calibration.
        cam=lab.d.camera('a075v_depth')
        coords=(hits-cam.xpos)@cam.xmat.reshape(3,3)
        f=h*.5/np.tan(np.radians(lab.m.camera('a075v_depth').fovy[0]/2))
        uv=np.floor(coords[:,:2]/np.maximum(-coords[:,2:],.001)*[f,-f]+[w/2,h/2]).astype(int)
        ok=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        measured=depth[uv[:,1].clip(0,h-1),uv[:,0].clip(0,w-1)]
        valid=ok&(measured>0)
        projected=cam.xpos+(hits-cam.xpos)*(measured/np.maximum(-coords[:,2],.001))[:,None]
        keep=(factor<1.6)&(~valid | (abs(projected[:,2]-z)<.013))
        if idx!=6:
            if idx!=3:keep &= valid & (abs(projected[:,2]-z)<.004)
            keep &= abs(hits@FORWARD-.39)<.065
            if idx<4:keep &= abs(hits@RIGHT)<.05
            else:keep &= abs(abs(hits@RIGHT)-.202)<.039
        hits=hits[keep]
        if idx==6:
            hits=hits[(hits@FORWARD>.46)&(hits@FORWARD<.83)]
            from transport_lab import GOALS
            scores=[]
            for x,y in GOALS:
                u,v=abs(hits@RIGHT-x),abs(hits@FORWARD-y)
                w,l=(.28,.095) if lab.index>=4 else (.069,.069)
                scores.append(np.count_nonzero(((abs(u-w)<.009)&(v<l+.01))|((abs(v-l)<.009)&(u<w+.01))))
            if max(scores)<5:raise ValueError("Goal not recognized")
            results.append(np.array([xyz(*GOALS[np.argmax(scores)])]))
            continue
        else:
            hits=hits[(hits@FORWARD>.28)&(hits@FORWARD<.51)]
        if len(hits)<3:raise ValueError(f'No reliable pixels for {idx}')
        groups=[hits] if idx<4 or idx==6 else [hits[hits@RIGHT<0],hits[hits@RIGHT>0]]
        centers=[]
        for pts in groups:
            if len(pts)<3:raise ValueError('Handle occluded')
            center=(pts.min(0)+pts.max(0))*.5
            if idx==6:
                u,v=pts@RIGHT,pts@FORWARD
                center=RIGHT*((u.min()+u.max())/2)+FORWARD*(v.max()-(.095 if lab.index>=4 else .069))
            center[2]=0 if idx==6 else HEIGHT[idx]+(.04 if idx>=4 else 0)
            centers.append(center)
        results.append(np.array(centers))
    return results

if __name__=='__main__':
    lab=Lab()
    with mj.Renderer(lab.m,480,640) as renderer:
        for i in range(6):
            lab.index=i
            lab.reset()
            try:
                p,q=locate(lab,lab.observe(renderer))
                print(i,p.round(3),q.round(3),lab.origin.round(3),lab.target.round(3))
            except ValueError as exc:print(i,exc)
