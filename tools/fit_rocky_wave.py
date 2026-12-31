"""Fine tune the Rocky V2 actor by supervised imitation. Run with mjlab's uv env."""
from pathlib import Path
import sys
import torch
import numpy as np
from torch import nn
from mjlab.tasks.velocity.config.rocky_v2.imitation import (
    REFERENCE, EXPERIMENT, PERIOD, SPEED, CLOCK_SIZE, encode_clock, gait_time
)
from mjlab.asset_zoo.robots.rocky_v2.rocky_v2_constants import (
    HOME_KEYFRAME, ROCKY_V2_LEG_JOINTS
)
from mjlab.utils.string import resolve_expr

torch.set_num_threads(2)
torch.manual_seed(42)
root=Path(__file__).resolve().parent
src=Path(sys.argv[1]).resolve()
dest=root/'logs'/EXPERIMENT/sys.argv[2]/'model_0.pt'
if dest.exists():
    raise FileExistsError(dest)
state=torch.load(src,map_location="cpu",weights_only=True)
print("Transferring from",src,flush=True)
with np.load(REFERENCE,allow_pickle=False) as demo:
    obs=torch.tensor(demo['observations'],dtype=torch.float32)
    targets=torch.tensor(demo['cycle'],dtype=torch.float32)
if obs.shape!=(450,57) or targets.shape!=(PERIOD,15):
    raise ValueError("Expected the 50 Hz Rocky V2 wave recording")
# The native recording stored a placeholder command. Match its actual pace.
obs[:,54]=SPEED
neutral=torch.tensor(resolve_expr(HOME_KEYFRAME.joint_pos,ROCKY_V2_LEG_JOINTS))
scale=torch.tensor([.25,.60,.25]*5)
steps=torch.arange(len(obs))
phase,ramp=gait_time(steps)
actions=(targets-neutral)/scale
teacher=actions[phase]*ramp
if (obs[1:,39:54]-teacher[:-1]).abs().max()>1e-5:
    raise ValueError("Joint command alignment error")
clock=encode_clock(steps)
actor=state['actor_state_dict']
critic=state['critic_state_dict']
for net in [actor,critic]:
    if net['mlp.0.weight'].shape[1]!=57:
        raise ValueError("Expected a 57-input Rocky checkpoint")
    for k,fill in [('_mean',0.),('_var',1.),('_std',1.)]:
        key='obs_normalizer.'+k
        net[key]=torch.cat((net[key],torch.full((1,CLOCK_SIZE),fill)),dim=1)
    w=net['mlp.0.weight']
    extension=torch.zeros(w.shape[0],CLOCK_SIZE)
    if net is actor:
        # Reduce sensitivity to out-of-distribution joint positions at transfer.
        # Preserve hidden representations while learning the additional clock.
        w.mul_(.05)
        extension.normal_(0,.085)
    net['mlp.0.weight']=torch.cat([w,extension],dim=1)
net=nn.Sequential(nn.Linear(57+CLOCK_SIZE,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),
                  nn.Linear(256,128),nn.ELU(),nn.Linear(128,15))
net.load_state_dict({k[4:]:v for k,v in actor.items() if k.startswith('mlp.')})
# Freeze the two internal learned layers. Fit the input projection and output
# head on the first 350 frames and reserve the final cycle for diagnostics.
for layer in [net[2],net[4]]:
    layer.requires_grad_(False)
mean=actor['obs_normalizer._mean']
std=actor['obs_normalizer._std']+.01
inputs=(torch.cat([obs,clock],dim=1)-mean)/std
def rmse(x,y):
    with torch.no_grad():
        return torch.rad2deg(((net(x)-y)*scale).square().mean().sqrt()).item()
print("Initial RMSE degrees",rmse(inputs[-100:],teacher[-100:]),flush=True)
opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.0015,weight_decay=1.e-4)
n=1600
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,n,eta_min=.00004)
for step in range(n):
    idx=torch.randint(0,350,(192,))
    x=inputs[idx].clone()
    y=teacher[idx].clone()
    # Cover randomized initial gait phases during the ramp. Keep both state
    # inputs and the last action noisy to resist errors in closed-loop rollouts.
    count=56
    alpha=torch.rand(count,1)
    loc=torch.randint(120,220,(count,))
    x[:count,:57]=inputs[0,:57]+alpha*(inputs[loc,:57]-inputs[0,:57])
    x[:count,57:]=alpha*inputs[loc,57:]
    y[:count]=alpha*teacher[loc]
    x[:,:57]+=torch.randn_like(x[:,:57])*.22
    loss=(((net(x)-y)*scale)**2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    sched.step()
    if step%400==399:
        print(step+1,"final-cycle target RMSE degrees",rmse(inputs[-100:],teacher[-100:]),flush=True)
if not torch.isfinite(loss) or rmse(inputs[-100:],teacher[-100:])>1.2:
    raise RuntimeError("Unreliable fit; do not use for PPO")
for k,v in net.state_dict().items():
    actor['mlp.'+k]=v
actor['distribution.std_param'].fill_(.025)
# PPO gets fresh optimizer moments. Iteration zero is the supervised seed.
state['optimizer_state_dict']['state'].clear()
for g in state['optimizer_state_dict']['param_groups']:
    g['lr']=1.e-5
state['infos']={'env_state':{'common_step_counter':0},'transfer':{
    'source':str(src),'previous_iteration':state['iter'],'demo':str(REFERENCE),
    'supervised_steps':n,'rmse_deg':rmse(inputs[-100:],teacher[-100:])}}
state['iter']=0
dest.parent.mkdir(parents=True,exist_ok=True)
tmp=dest.with_suffix('.partial')
torch.save(state,tmp)
tmp.rename(dest)
print("Saved",dest,flush=True)
