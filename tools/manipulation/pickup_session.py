"""Stationary pickup only. Antithetic evolutionary policy search over IK corrections."""
import contextlib,io,time,sys
from pathlib import Path
from dual_test import Dual,Controller,Lab,mj,np,point,inspection_pitch
from vision_pick import rays,colors

def scene(n):
    rng=np.random.default_rng(90271+n)
    group=n%5
    shape=['box','sphere','cylinder','pad','bar'][group]
    size=rng.uniform(.012,.030)
    h=size if group==1 else rng.uniform(.018,.031)
    dims=[[size,rng.uniform(.014,.029),h],[size],[size,h]]
    grams=rng.uniform(40,160 if group!=4 else 450)
    prop=(shape,dims[group],grams) if group<3 else None
    with contextlib.redirect_stdout(io.StringIO()):
        t=Lab(knobs=group==4,prop=prop)
    t.index=[0,0,0,1,5][group]
    t.reset()
    m,d,e=t.m,t.d,t.robot
    idx=m.body_rootid==t.obj
    scale=grams/(1000*m.body_mass[idx].sum())
    m.body_mass[idx]*=scale
    m.body_inertia[idx]*=scale
    m.geom_friction[idx[m.geom_bodyid],0]=rng.uniform(.22,1.08)
    m.actuator_forcerange[:]*=rng.uniform(.82,1.,(17,1))
    m.tendon_range[:]*=rng.uniform(.75,1.25,(6,1))
    mj.mj_setConst(m,d)
    t.reset()
    if group==4:
        with contextlib.redirect_stdout(io.StringIO()):
            c=Dual(t)
        t.origin=d.joint('prop5_free').qpos[:3].copy()
        width=.05
    else:
        if group==3:h=.03
        c=Controller.__new__(Controller)
        c.lab=t
        c.sim=mj.MjData(m)
        c.phase='Lift'
        c.hand=[2]
        c.ref=e.neutral.copy()
        c.ref[3:6]+=[-.18,.65,-.65]
        d.qpos[e.q]=c.ref
        c.control=np.r_[c.ref,0.,0.]
        d.ctrl[:]=c.control
        t.origin=np.array([rng.uniform(.029,.068),rng.uniform(-.292,-.263),h])
        q=d.joint(t.name+'_free').qpos
        q[:3]=t.origin
        mj.mju_axisAngle2Quat(q[3:],np.array([0.,0.,1.]),rng.uniform(-1.57,1.57))
        inspection_pitch(t)
        c.start={2:point(d,2).copy()}
        with mj.Renderer(m,240,320) as sensor:
            obs=t.observe(sensor)
        mask=colors(obs['rgb'])[t.index]
        o,v=rays(t,'a075v_rgb',np.argwhere(mask),mask.shape)
        pts=o+v*((h-o[2])/v[:,2:3])
        pts=pts[(abs(pts[:,0]-.05)<.072)&(abs(pts[:,1]+.28)<.08)]
        if len(pts)<5:raise ValueError('target obscured')
        lo,hi=np.percentile(pts,[1,99],axis=0)
        width=hi[0]-lo[0]
        c.pick={2:(hi+lo)/2+rng.normal(0,[.001,.001,0])}
    return c,shape,width,grams

def trial(c,width,w,end):
    t=c.lab
    d=t.d
    dual=len(c.hand)==2
    good=0
    peak=0
    tiltmax=0
    effort=0
    near=0
    best=0
    for k in range(565):
        if time.monotonic()>=end:raise TimeoutError
        fb=t.feedback()
        tilt=np.arccos(np.clip(d.body('Base_Link').xmat[8],-1,1))
        tiltmax=max(tiltmax,tilt)
        if tilt>.35 or d.qpos[2]<.18:return -20.,False,peak,best
        u=np.clip((k-30)/145,0,1)
        lift=np.clip((k-290)/120,0,1)
        close=np.clip((265-k)/85,0,1)
        targets={}
        for i in c.hand:
            j=i+13
            x=np.array([1,(width-.05)*40,dual,lift,fb['position'][j],abs(fb['effort'][j]),tilt*5])
            a=np.tanh(w@np.clip(x,-2,2))
            if hasattr(c,"coach"):c.coach.checkpoint_calls+=1
            p=c.pick[i]+[.012*a[0],.012*a[1],.012+.012*a[2]+lift*(.061+.014*a[3])]
            targets[i]=c.start[i]*(1-u)+u*p
            c.control[j]=(getattr(c,'opening',.93)+.11*a[4])*close
        c.solve(targets)
        t.advance(c.control)
        if k==245:near=np.mean([np.exp(-np.linalg.norm(point(d,i)-c.pick[i])/.04) for i in c.hand])
        effort+=np.mean(abs(d.actuator_force))/565
        if k>=290:
            z=d.xpos[t.obj,2]-t.origin[2]
            peak=max(peak,z)
            good=good+1 if t.hold and z>=.03 else 0
            best=max(best,good)
    ok=good>=150
    score=15*ok+10*min(good/150,1)+5*near+4*(1-tiltmax/.35)-3*effort
    score+=6*min(peak/.05,1)-12*(best>0 and good==0)-8*max(best-good,0)/275
    return float(score),ok,peak,best

def main():
    start=time.monotonic()
    test='--smoke' in sys.argv
    end=start+(100 if test else 14400)
    out=Path('pickup_runs')/time.strftime('%Y%m%d_%H%M%S')
    if not test:out.mkdir(parents=True)
    print('stationary only',out,'cutoff',time.ctime(time.time()+end-start),flush=True)
    w=np.zeros((5,7))
    n=0
    rng=np.random.default_rng(673)
    while time.monotonic()<end:
        try:
            c,name,width,g=scene(n)
            t=c.lab
            initial=t.d.qpos.copy(),t.d.ctrl.copy(),c.ref.copy()
            noise=rng.normal(size=w.shape)
            results=[]
            for sign in (1,-1):
                t.reset()
                t.d.qpos[:],t.d.ctrl[:],c.ref[:]=initial
                t.origin=t.d.joint(t.name+'_free').qpos[:3].copy()
                c.control[:]=initial[1]
                mj.mj_forward(t.m,t.d)
                results.append(trial(c,width,w+sign*.08*noise,end))
                print(n,name,round(g),sign,results[-1],flush=True)
                if test:break
            if test:
                if n>=4:return
            else:
                w=np.clip(w+.008*np.clip((results[0][0]-results[1][0])/5,-1,1)*noise,-1,1)
                tmp=out/'saving.npz'
                np.savez(tmp,weights=w,pair=n)
                tmp.replace(out/'latest.npz')
                if n%50==0:np.savez(out/f'pair_{n}.npz',weights=w,pair=n)
        except TimeoutError:break
        except ValueError as exc:print(n,'skipped',exc,flush=True)
        n+=1
    print('cutoff reached; stopped',flush=True)
if __name__=='__main__':main()
