from dual_test import Controller,Lab,mj,np,point,inspection_pitch
class Tip(Controller):
    def __init__(self,t):
        self.lab=t
        self.sim=mj.MjData(t.m)
        self.phase='Push'
        t.index=0
        t.reset()
        d=t.d
        self.ref=t.robot.neutral.copy()
        self.ref[3:6]+=[-.18,.65,-.65]
        d.qpos[t.robot.q]=self.ref
        self.control=np.r_[self.ref,0.,0.]
        d.ctrl[:]=self.control
        d.joint('object_free').qpos[:]=[.044,-.28,.047,1,0,0,0]
        inspection_pitch(t)
        self.start=point(d,2)
    def locate(self,height):
        from vision_pick import rays
        t=self.lab
        with mj.Renderer(t.m,480,640) as sensor:
            rgb=t.observe(sensor)['rgb']
        r,g,b=rgb.astype(float).transpose(2,0,1)
        mask=(r>100)&(g<.59*r)&(b<.32*r)
        origin,v=rays(t,'a075v_rgb',np.argwhere(mask),mask.shape)
        pts=origin+v*((height-origin[2])/v[:,2:3])
        pts=pts[(abs(pts[:,0]-.075)<.11)&(abs(pts[:,1]+.28)<.06)]
        print('visible',len(pts),pts.min(0),pts.max(0))
        return (pts.min(0)+pts.max(0))/2
    def step(self,k):
        t=self.lab
        if k==0:self.upright=self.locate(.047)
        if k==335:self.center=self.locate(.017)
        u=np.clip((k-20)/100,0,1)
        goal=np.array([-.006+.085*np.clip((k-140)/120,0,1),-.28,.099+.075*np.clip((k-260)/75,0,1)])
        goal[:2]+=self.upright[:2]-[.044,-.28]
        if k<335:self.solve({2:self.start*(1-u)+u*goal})
        if k>=335:
            self.control[15]=.92*np.clip((k-335)/60,0,1)*np.clip((635-k)/85,0,1)
            a=np.clip((k-415)/120,0,1)
            self.solve({2:(1-a)*goal+a*(self.center+[0,0,.011+.075*np.clip((k-670)/120,0,1)])})
        t.advance(self.control)
        if k%50==0:print(k,point(t.d,2).round(3),t.d.xpos[t.obj].round(3),round(t.d.xmat[t.obj,8],2))
if __name__=='__main__':
    c=Tip(Lab(tip=True))
    for k in range(851):c.step(k)
