"""GraspNet baseline inference, single-frame, using torch operators on Windows."""
import sys,types
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace

def furthest_point_sampling(x,n):
    dist=torch.full_like(x[:,:,0],1e10)
    idx=torch.zeros(1,dtype=torch.long,device=x.device)
    out=[]
    for _ in range(n):
        out.append(idx)
        dist=torch.minimum(dist,((x-x.index_select(1,idx))**2).sum(-1))
        idx=dist.argmax(1)
    return torch.stack(out,1).int()

def gather_points(f,i):
    return f.index_select(2,i.flatten().long()).reshape(1,f.size(1),*i.shape[1:])
group_points=gather_points

def three_nn(a,b):
    v,i=torch.cdist(a,b).topk(3,largest=False)
    return v.square(),i.int()

def three_interpolate(f,i,w):
    return (group_points(f,i)*w.unsqueeze(1)).sum(-1)

def query(a,x,r,n,rot=None,lo=None,hi=None):
    chunks=[]
    ids=torch.arange(x.size(1),device=x.device,dtype=torch.int32)
    for start in range(0,a.size(1),96):
        s=slice(start,start+96)
        p=x[:,None]-a[:,s,None]
        if rot is None:mask=p.square().sum(-1)<r*r
        else:
            p=p@rot.reshape(1,-1,3,3)[:,s]
            mask=(p[...,1:].square().sum(-1)<r*r)&(p[...,0]>lo)&(p[...,0]<hi)
        z=torch.where(mask,ids,x.size(1)).topk(n,largest=False).values
        chunks.append(torch.where(z==x.size(1),z[:,:,:1]%x.size(1),z))
    return torch.cat(chunks,1)
ball_query=query
def cylinder_query(a,x,rot,r,lo,hi,n):
    return query(a,x,r,n,rot,lo,hi)

def unused(*args):
    raise RuntimeError('Training is unsupported')

class Baseline:
    source='GraspNet'
    def __init__(self,root,checkpoint):
        sys.path[:0]=[str(root/sub) for sub in ('','models','utils','pointnet2')]
        sys.modules['pointnet2._ext']=sys.modules[__name__]
        knn=types.ModuleType('knn_modules')
        knn.knn=unused
        sys.modules['knn_modules']=knn
        from graspnet import GraspNet,pred_decode
        self.decode=pred_decode
        self.net=GraspNet(is_training=False)
        self.net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['model_state_dict'])
        self.net.cuda().eval()

    @torch.inference_mode()
    def get_grasp(self,points,options):
        idx=np.random.default_rng(42).choice(len(points),20000,replace=len(points)<20000)
        y=self.net({'point_clouds':torch.from_numpy(points[idx]).unsqueeze(0).cuda()})
        raw=self.decode(y)[0].cpu().numpy()
        return [SimpleNamespace(score=g[0],width=g[1],rotation_matrix=g[4:13].reshape(3,3),
            translation=g[13:16]) for g in raw if np.isfinite(g).all() and g[0]>0]

if __name__=='__main__':
    from pickup_session import scene
    from rocky_skills import detect
    base=Path(__file__).resolve().parents[3]
    engine=Baseline(base/'graspnet-baseline',base/'checkpoint-rs.tar')
    c,_,_,_=scene(50000)
    proposals=detect(c.lab,engine)
    print('proposals',len(proposals),'near',sum(np.linalg.norm(g.center-c.pick[2])<.045 for g in proposals))
