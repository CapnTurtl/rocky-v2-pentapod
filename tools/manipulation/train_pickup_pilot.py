"""Bounded stationary demonstration, behaviour cloning, policy search and paired evaluation."""
from pathlib import Path
import hashlib,json,gc,sys,time
import numpy as np
from pickup_coach import Coach
from rocky_graspnet import Baseline
from grasp_recovery import run

here=Path(__file__).resolve().parent
source=here/'pickup_runs/20270102_032304/latest.npz'
digest=hashlib.sha256(source.read_bytes()).hexdigest()
if digest!='7dcfbb11b06a79e2b6e6fa8cfbd4b9aef728758dc28b04c6e33d46271e3ed103':
    raise RuntimeError('Unexpected parent file')
with np.load(source) as data:
    parent=data['weights']
    assert int(data['pair'])==15152 and parent.shape==(5,7)
base=here.parents[2]
import os
out=Path(os.environ['ROCKY_SESSION']) if 'ROCKY_SESSION' in os.environ else here/'pickup_pilots'/time.strftime('%Y%m%d_%H%M%S')
out.mkdir(parents=True,exist_ok=True)
print(out,'parent',digest,flush=True)

def save(name,policy):
    np.savez(out/'pending.npz',parent=parent,parent_pair=15152,parent_sha256=digest,
             policy=policy,blend=.15)
    (out/"pending.npz").replace(out/(name+".npz"))
def episode(case,seed,stage,policy,retries=0):
    gc.collect()
    coach=Coach(seed,policy,legacy="--legacy" in sys.argv)
    coach.parent=parent
    if "ROCKY_SESSION" in os.environ:coach.scene_seed=seed
    _,t,name,_,frames,result,attempts=run(50000+case,engine,parent,coach,retries)
    ok=bool(result[1])
    reason='held' if ok else ('no view' if not attempts else 'lost during hold' if coach.best else
             'insufficient lift' if coach.peak>.004 else 'no lift')
    reward=5*ok+min(1,coach.peak/.05)+2*min(1,coach.best/150)-.1*min(1,coach.slips/100)
    if "--legacy" not in sys.argv:
        reward+=.2*coach.best/150+.1*min(coach.peak/.07,1)
        if coach.data:reward-=.04*np.mean(np.square(np.array([r[1] for r in coach.data])))
    record=dict(case=case,seed=seed,name=name,stage=stage,ok=ok,reason=reason,
        peak=coach.peak,hold=coach.best/50,reward=reward,attempts=attempts,
        events=coach.events,slip_frames=coach.slips,load_samples=len(coach.balance),
        load_center=np.median(coach.load_centers,axis=0).tolist() if coach.load_centers else None,
        load_trim=coach.offset,parent_calls=coach.checkpoint_calls)
    print('RESULT',stage,seed,name,reason,round(reward,3),coach.checkpoint_calls,flush=True)
    with (out/'scores.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    if ok and stage=='demo':
        assert coach.checkpoint_calls
        x,y,ctrl=map(np.array,zip(*coach.data[coach.first:]))
        np.savez_compressed(out/f'demo_{seed}.npz',x=x,y=y,controls=ctrl,
            qpos=np.stack([f[0] for f in frames[coach.first:]]),seed=seed)
    return reward

if __name__=='__main__':
    (out/"config.json").write_text(json.dumps(dict(parent=digest,legacy="--legacy" in sys.argv,order=[0,3,4,6,7,1,2,5],nominal_rate_hz=50)))
    engine=Baseline(base/'graspnet-baseline',base/'checkpoint-rs.tar')
    order=[0,3,4,6,7,1,2,5]
    for k in order:episode(k,7100+k,'demo',None,3 if k==2 else 0)
    demos=sorted(out.glob('demo_*.npz'))
    if not demos:raise RuntimeError('No successful demonstrations')
    x,y=[np.concatenate([np.load(p)[key] for p in demos]) for key in ('x','y')]
    # Ridge fit of bounded incremental actions, using successful sequences only.
    policy=np.linalg.solve(x.T@x+2*np.eye(x.shape[1]),x.T@np.arctanh(y.clip(-.96,.96))).T
    save('bc',policy)
    print('BC',len(demos),len(x),'steps, MSE',np.mean((np.tanh(x@policy.T)-y)**2),flush=True)
    rng=np.random.default_rng(15152)
    for k in order:
        eps=rng.normal(size=policy.shape)
        scores=[episode(k,8100+k,'rl'+sign,policy+d*.025*eps) for sign,d in [('+',1),('-',-1)]]
        policy=policy+.002*np.clip(scores[0]-scores[1],-1,1)*eps
        save('refined',policy)
    for k in order:
        for label,p in [('parent',None),('refined',policy)]:
            episode(k,9100+k,label,p)
    print('Finished. No automatic promotion.',flush=True)
