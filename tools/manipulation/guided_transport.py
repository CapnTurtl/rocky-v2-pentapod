"""Camera-guided transport prototype. Lab.advance is the independent task judge."""
import argparse
import time
import numpy as np
import mujoco as mj
from vision_pick import locate
from transport_lab import Lab, LABELS, camera
from ik_guide import point

UP=np.array([0.,0.,1.])

class Controller:
    def __init__(self,lab,renderer):
        self.lab=lab
        self.sim=mj.MjData(lab.m)
        self.reset(renderer)

    def reset(self,renderer):
        t=self.lab
        t.reset()
        self.phase='Acquire'
        self.count=0
        self.attempt=0
        self.ref=t.robot.neutral.copy()
        self.control=np.r_[self.ref,0.,0.]
        self.hand=[2] if t.index<4 else [2,3]
        self.last=0
        self.failed=False
        self.homes={i:self.tip(i,t.d)-t.d.qpos[:3] for i in range(1,6)}
        try:
            picks,goal=locate(t,t.observe(renderer))
        except ValueError as exc:
            self.phase=str(exc)
            self.failed=True
            return
        self.goal=goal[0]
        self.pick=dict(zip(self.hand,picks))
        self.center=picks.mean(0)
        self.destination=self.center.copy()
        self.destination[:2]-=([-.015,-.292] if len(self.hand)==1 else [-.18,-.22])
        self.stance=[i for i in [1,3,5,2,4] if i not in self.hand]
        self.enter('Approach')

    def enter(self,phase):
        self.phase=phase
        self.count=0
        self.initial=self.control.copy()
        self.start={i:self.tip(i,self.lab.d) for i in self.hand}
        self.base=self.lab.d.qpos[:3].copy()
        print(phase,self.base.round(3),self.lab.d.xpos[self.lab.obj].round(3),self.lab.d.qpos[6].round(3),flush=True)

    def tip(self,i,d):
        if i in (2,3):return point(d,i)
        return d.site(f'Claw{i}_tip').xpos.copy()

    def solve(self,targets):
        t=self.lab
        e=t.robot
        m=t.m
        sim=self.sim
        sim.qpos[:]=t.d.qpos
        if self.phase in ("Approach","Brace","Carry"):
            sim.qpos[3:7]=[1,0,0,0]
        sim.qpos[e.q]=self.ref
        ids=m.actuator_trnid[:15,0].reshape(5,3)
        for _ in range(4):
            mj.mj_kinematics(m,sim)
            mj.mj_camlight(m,sim)
            for leg,goal in targets.items():
                joints=ids[leg-1]
                if leg in (2,3):
                    p=point(sim,leg)
                else:
                    b=sim.body(f'Claw{leg}')
                    p=b.xpos+b.xmat.reshape(3,3)@m.site(f'Claw{leg}_tip').pos
                J=np.cross(sim.xaxis[joints],p-sim.xanchor[joints]).T
                delta=J.T@np.linalg.solve(J@J.T+.00002*np.eye(3),goal-p)
                q=m.jnt_qposadr[joints]
                sim.qpos[q]=np.clip(sim.qpos[q]+np.clip(delta,-.07,.07),*m.jnt_range[joints].T)
        self.ref+=np.clip(sim.qpos[e.q]-self.ref,-.018,.018)
        self.control[:15]=self.ref

    def spread(self,i):
        if i==1:return np.array([-.02,-.065,0])
        if i==3 and len(self.hand)==1:return np.array([.018,-.044,0])
        if i==4 and len(self.hand)==2:return np.array([-.06,-.104,0])
        return np.zeros(3)

    def walk(self,destination,legs):
        t=self.lab
        delta=destination[:2]-t.d.qpos[:2]
        distance=np.linalg.norm(delta)
        if self.count>=1000:
            self.failed=True
            self.phase="Reach timeout"
            return False
        if distance<.012:
            return True
        pace=min(.037 if len(legs)==5 else .021,distance*.7)
        stride=t.d.body("Base_Link").xmat.reshape(3,3).T@np.r_[delta/distance*pace*2,0.]
        stride[2]=0
        targets={}
        for index,i in enumerate(legs):
            phase=(self.count/100-index/len(legs))%1

            swing=.23 if len(legs)==5 else .21
            u=min(1,phase/swing)
            shift=stride*((1+swing)*.5-phase-(1-u+np.sin(2*np.pi*u)/(2*np.pi)))
            lift=(.037 if len(legs)==5 else .025)*np.sin(np.pi*u)**2
            spread=np.zeros(3)
            if self.phase=="Approach":
                spread=self.spread(i)*np.clip((.17-distance)/.15,0,1)
            else:
                spread=self.spread(i)
            targets[i]=t.d.qpos[:3]+self.homes[i]+spread+min(1,self.count/40)*(shift+lift*UP)
        if self.phase=='Carry':
            targets={i:p for i,p in targets.items() if i not in self.hand}
        self.solve(targets)
        return False

    def step(self):
        if self.failed or self.phase=='Done':return
        t=self.lab
        fb=t.feedback()
        tilt=np.degrees(np.arccos(np.clip(t.d.body('Base_Link').xmat[8],-1,1)))
        if tilt>20 or t.d.qpos[2]<.18:
            self.failed=True
            self.phase='Balance stop'
            return
        self.count+=1
        if self.phase=="Carry":
            weak=any(fb["position"][i+13]<.05 and abs(fb["effort"][i+13])<.065 for i in self.hand)
            self.last=self.last+1 if weak else 0
            if self.last>=10:
                self.phase="Grip loss stop"
                self.failed=True
                return
        if self.phase=="Carry" and self.count%100==0:print("stride",t.d.qpos[:7].round(3),t.d.xpos[t.obj].round(3),flush=True)
        if self.phase=='Approach':
            if self.walk(self.destination,[1,3,5,2,4]):
                self.enter('Brace')
        elif self.phase=='Carry':
            if self.walk(self.delivery,self.stance):
                self.enter('Lower')
        else:
            durations={'Brace':85,'Raise':100,'Open':80,'Reach':115,'Descend':110,
                       'Grip':110,'Lift':120,'Lower':110,'Release':95,'Withdraw':100,'Stand':125}
            u=min(1,self.count/durations[self.phase])
            u=u*u*(3-2*u)
            targets={}
            for i in self.hand:
                p=self.pick[i]
                gap=[.015,.013,.014,.01,.012,.012][t.index]
                home=t.d.qpos[:3]+self.homes[i]
                drop=p+self.goal-self.center* [1,1,0]
                goal={'Raise':home+.085*UP,'Reach':p+.08*UP,'Descend':p+gap*UP,
                      'Lift':p+.079*UP,'Lower':drop+gap*UP,'Withdraw':drop+.09*UP,
                      'Stand':home}.get(self.phase,self.start[i])
                targets[i]=self.start[i]+u*(goal-self.start[i])
                if self.phase in ('Open','Grip','Release','Stand'):
                    target=0 if self.phase in ('Grip','Stand') else np.radians([52,58,50,31,45,45][t.index])
                    self.control[15+i-2]=(1-u)*self.initial[15+i-2]+u*target
            if self.phase=='Brace':
                self.solve({i:t.d.qpos[:3]+self.homes[i]+self.spread(i) for i in range(1,6)})
            else:self.solve(targets)
            if u>=1:
                if self.phase=='Grip':
                    blocked=all(fb['position'][i+13]>.055 and abs(fb['effort'][i+13])>.065 for i in self.hand)
                    if not blocked:
                        if self.attempt==0:
                            self.attempt+=1
                            self.enter('Open')
                        else:
                            self.failed=True
                            self.phase='Grip unconfirmed'
                    else:self.enter('Lift')
                elif self.phase=='Lift':

                    self.delivery=t.d.qpos[:3]+(self.goal-self.center)*[1,1,0]
                    self.enter('Lower' if np.linalg.norm((self.goal-self.center)[:2])<=.018 else 'Carry')
                else:
                    seq=list(durations)+['Done']
                    self.enter(seq[seq.index(self.phase)+1])
        t.advance(self.control)

def main():
    import mujoco.viewer
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--cases',type=int,nargs='+',default=list(range(6)))
    args=parser.parse_args()
    t=Lab()
    with mj.Renderer(t.m,480,640) as renderer:
        c=Controller(t,renderer)
        if args.check:
            for i in args.cases:
                t.index=i
                c.reset(renderer)
                for _ in range(3300):
                    c.step()
                    if c.failed or c.phase=='Done':break
                print('RESULT',i,c.phase,t.success,t.d.xpos[t.obj],flush=True)
            return
        keys=[]
        paused=False
        mode=0
        with mujoco.viewer.launch_passive(t.m,t.d,key_callback=keys.append,show_left_ui=False,show_right_ui=False) as v:
            cam=camera()
            v.cam.lookat[:]=cam.lookat
            v.cam.distance=cam.distance
            v.cam.azimuth=cam.azimuth
            v.cam.elevation=cam.elevation
            v.opt.geomgroup[:]=t.opt.geomgroup
            v.opt.sitegroup[:]=0
            while v.is_running():
                start=time.perf_counter()
                with v.lock():
                    while keys:
                        k=keys.pop(0)
                        if k==32:paused=not paused
                        if k==67:
                            mode=(mode+1)%3
                            v.cam.type=mj.mjtCamera.mjCAMERA_FIXED if mode else mj.mjtCamera.mjCAMERA_FREE
                            if mode:v.cam.fixedcamid=t.m.camera(['','a075v_rgb','a075v_depth'][mode]).id
                        if k in [71,82] or 49<=k<=54:
                            if k==71:t.zone=(t.zone+1)%3
                            if 49<=k<=54:t.index=k-49
                            c.reset(renderer)
                    if not paused:c.step()
                v.set_texts((None,None,f'{LABELS[t.index]}   {c.phase}   |   {["Orbit","Onboard RGB","Depth lens view"][mode]}\nC Camera   1-6 Object   G Goal   R Reset   Space Pause',''))
                v.sync()
                time.sleep(max(0,.02-time.perf_counter()+start))

if __name__=='__main__':main()
