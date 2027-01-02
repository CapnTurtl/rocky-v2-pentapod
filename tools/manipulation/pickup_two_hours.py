"""Wall-clock bounded stationary controller training. One GPU process, monitored locally."""
import os,time,subprocess,sys,json,traceback
from pathlib import Path
here=Path(__file__).resolve().parent

def supervise():
    start=time.time()
    folder=here/'pickup_pilots'/time.strftime('farm_%Y%m%d_%H%M%S')
    folder.mkdir(parents=True)
    stop=start+7200
    cfg=dict(start=start,stop=stop,parent=15152,stages_minutes=[25,85,10],objects=8)
    (folder/'config.json').write_text(json.dumps(cfg))
    print(folder,time.ctime(start),time.ctime(stop),flush=True)
    env=dict(os.environ,ROCKY_SESSION=str(folder),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
    failures=0
    while time.time()<stop-12 and failures<5:
        with (folder/'worker.log').open('a') as log:
            p=subprocess.Popen([sys.executable,'-B','-u',__file__,'worker'],cwd=here,env=env,stdout=log,stderr=subprocess.STDOUT)
            print('worker',p.pid,time.ctime(),flush=True)
            last=time.time()
            while p.poll() is None:
                elapsed=time.time()
                last=max(last,(folder/'worker.log').stat().st_mtime)
                if elapsed>=stop or elapsed-last>240:
                    p.kill()
                    p.wait()
                    break
                time.sleep(min(5,stop-elapsed))
            if p.returncode==0:break
            failures+=1
            print('worker exit',p.returncode,time.ctime(),flush=True)
    print('Stopped',time.ctime(),flush=True)

def worker():
    import train_pickup_pilot as t
    import numpy as np
    out=t.out
    start=json.loads((out/'config.json').read_text())['start']
    t.engine=t.Baseline(t.base/'graspnet-baseline',t.base/'checkpoint-rs.tar')
    order=[0,3,4,6,7,1,2,5]
    def fit():
        files=list(out.glob('demo_*.npz'))
        if not files:return None
        gram=np.eye(41)*2
        cross=np.zeros((41,8))
        for f in files:
            with np.load(f) as demo:
                x=demo['x']
                gram+=x.T@x
                cross+=x.T@np.arctanh(demo['y'].clip(-.96,.96))
        policy=np.linalg.solve(gram,cross).T
        assert np.isfinite(policy).all()
        t.save('bc',policy)
        print('cloned',len(files),time.ctime(),flush=True)
        return policy
    def attempt(i,stage,weights,retries):
        try:
            return t.episode(order[i%8],dict(demo=21000,rl=41000,test=61000)[stage.split('_')[0]]+i,stage,weights,retries)
        except ValueError:
            traceback.print_exc()
            return None
    progress=out/'progress.json'
    state=json.loads(progress.read_text()) if progress.exists() else dict(demo=0,rl=0,test=0)
    def tick(key):
        state[key]+=1
        tmp=out/'state.tmp'
        tmp.write_text(json.dumps(state))
        tmp.replace(progress)
    while time.time()<start+1500:
        attempt(state['demo'],'demo',None,3)
        tick('demo')
        if state['demo']==1 or state['demo']%8==0:fit()
    if (out/'refined.npz').exists():
        with np.load(out/'refined.npz') as f:policy=f['policy']
    else:policy=fit()
    if policy is None:raise RuntimeError('no demonstrations')
    while time.time()<start+6600:
        i=state['rl']
        noise=np.random.default_rng(i+15152).normal(size=policy.shape)
        pair=[attempt(i,'rl_'+tag,policy+sign*.025*noise,1) for sign,tag in [(1,'plus'),(-1,'minus')]]
        if None not in pair:
            policy+=.002*np.clip(pair[0]-pair[1],-1,1)*noise
            assert np.isfinite(policy).all()
            t.save('refined',policy)
        tick('rl')
    while time.time()<start+7190:
        i=state['test']
        attempt(i,'test_parent',None,0)
        if time.time()<start+7190:attempt(i,'test_refined',policy,0)
        tick('test')
    print('finished',flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:worker()
    else:supervise()
