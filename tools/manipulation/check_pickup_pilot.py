"""Check lineage and paired first-attempt scores without touching a checkpoint."""
from pathlib import Path
import json, hashlib, sys
import numpy as np

def verify(folder):
    rows=[json.loads(s) for s in (folder/'scores.jsonl').read_text().splitlines()]
    raw=Path(__file__).resolve().parent/'pickup_runs/20270102_032304/latest.npz'
    digest=hashlib.sha256(raw.read_bytes()).hexdigest()
    source=np.load(raw)
    assert int(source['pair'])==15152
    policies=[]
    for name in ['bc','refined']:
        with np.load(folder/(name+'.npz')) as checkpoint:
            assert checkpoint['parent_sha256'].item()==digest
            assert np.array_equal(checkpoint['parent'],source['weights'])
            assert np.isfinite(checkpoint['policy']).all()
            policies.append(checkpoint['policy'])
    assert np.linalg.norm(policies[0]-policies[1])>0
    steps=0
    for row in rows:
        if row['stage']=='demo':
            path=folder/("demo_%d.npz"%row['seed'])
            assert path.exists()==row['ok']
            if row['ok']:
                with np.load(path) as demo:
                    assert len(demo['qpos'])==len(demo['controls'])==len(demo['x'])==len(demo['y'])
                    assert all(np.isfinite(demo[key]).all() for key in ['x','y','controls','qpos'])
                    steps+=len(demo['x'])
    print('verified parent',digest,'steps',steps)
    summary=['# Stationary pickup pilot','',f'Parent checkpoint 15,152 · {steps} successful control steps','',
             'Each test uses a new random seed and the same eight object setups. The baseline includes the same IK and safeguards. Only the extra learned correction differs. No retries during evaluation.','',
             '| Object | Baseline hold (s) | Refined hold (s) |','|---|---:|---:|']
    for stage in ('demo','rl+','rl-','parent','refined'):
        subset=[r for r in rows if r['stage']==stage]
        print(stage,sum(r['ok'] for r in subset),len(subset))
        assert len(subset)==8
    def stage_map(s):return {r['seed']:r for r in rows if r['stage']==s}
    a,b=stage_map('parent'),stage_map('refined')
    assert a.keys()==b.keys() and len(a)==8
    assert not set(a)&{r['seed'] for r in rows if r['stage'] not in ('parent','refined')}
    for seed in sorted(a):
        left,right=a[seed],b[seed]
        assert left['name']==right['name']
        print(left['name'],left['hold'],right['hold'])
        summary.append(f"| {left['name']} | {left['hold']:.2f} | {right['hold']:.2f} |")
    summary.extend(['',f"Successful trials out of eight — baseline {sum(r['ok'] for r in a.values())}, refined {sum(r['ok'] for r in b.values())}.",
                    '', 'Success requires the object to remain at least 3 cm above its starting height with a confirmed grip for the last 3 seconds. Small sample. No automatic deployment.'])
    (folder/'report.md').write_text('\n'.join(summary),encoding='utf-8')

if __name__=='__main__':verify(Path(sys.argv[1]))
