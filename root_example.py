"""Recover the root budgets used in the Ketton illustration (first BC fit)."""
from pathlib import Path
import argparse
from types import SimpleNamespace
from unittest.mock import patch
from run import SEEDS, runner, torch, np, threadpool_limits
from scipy.special import expit
from aperture import d8redis
from aperture.cohort import BAND
if __package__:
    from .component_scores import forest
    from .intervene import BASE, select, validate
    from .traffic import traffic
else:
    from component_scores import forest
    from intervene import BASE, select, validate
    from traffic import traffic


class Roots:
    def __init__(self,T):
        self.T=T
        self.forward=d8redis.Redistribute.forward

    def apply(self,z,g,labels):
        T=self.T
        root=np.arange(len(T.parent),dtype='i4')
        for i in range(len(root)-1,-1,-1):
            p=T.parent[i]
            if p>=0:
                assert p>i
                root[i]=root[p]
        ix=labels.cpu().numpy().ravel().astype('i8')
        active=ix>=0
        assert np.array_equal(T.node[BAND:-BAND].ravel()[active],ix[active])
        roots,index=np.unique(root[ix[active]],return_inverse=True)
        n=len(roots)
        tag=np.zeros(len(ix),dtype='i4')
        tag[active]=index+1
        self.data=dict(root=tag.reshape(z.shape[-3:]),size=np.bincount(index,minlength=n))
        assert self.data['size'].sum()==active.sum()
        for name,table in [('global',torch.where(labels>=0,0,-1)),('branch',labels)]:
            ctx=SimpleNamespace()
            out=self.forward(ctx,z,g,table)
            a,b=ctx.cache[:2]
            _,_,across,_=traffic(T.parent,ix,a,b)
            change=expit(b[active])-expit(a[active])
            change=np.bincount(index,weights=change,minlength=n)
            assert abs(abs(change).sum()/2-across)<1.e-7
            self.data[name+'_change']=change
            self.data['initial']=np.bincount(index,weights=expit(a[active]),minlength=n)
        return out


@torch.inference_mode()
def create(args):
    arm=BASE['actual']
    src='BC'
    if arm not in runner.MODULES:
        runner.MODULES=[*runner.MODULES,arm]
    seed=SEEDS[0]
    location=select(args.models,src,arm,seed)
    validate(location,src,arm,seed)
    net,cfg=runner.load_model(location,args.device)
    runner.runtime(seed)
    obs=args.fields/'test'/'g32'/'inputs'/'WF_base_test_277'/'bands.npz'
    x=runner.prepare(runner.observations(obs,args.device,True),cfg)
    raw=runner.conditioned_prediction(net.network,x,dict(runner.OPTIONS,amp=x.low.is_cuda))['oil']
    x.other=x.other[:,:5].clone()
    z=torch.logit(torch.as_tensor(raw,dtype=torch.float32,device=x.dry.device)[None,None],eps=1.e-6)
    observer=Roots(forest(x))
    with patch.object(d8redis,'Redistribute',observer):
        net.apply_field(x,z)
    data=observer.data
    a=data['global_change']
    print('Components:',len(a),'Minimum cross-root change:',abs(a).sum()/2)
    print('Largest absolute changes, eligible sites and initial masses')
    for i in np.argsort(-abs(a))[:8]:
        print(i+1,round(a[i],3),data['size'][i],round(data['initial'][i],3))
    args.out.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(args.out,**data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fields',type=Path,default=Path('registered'))
    p.add_argument('--models',default='weights/{source}/{seed}')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--fraction',type=float)
    p.add_argument('--out',type=Path,default=Path('roots.npz'))
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.device=='cuda' and args.fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.fraction)
    with threadpool_limits(1,user_api='blas'):
        create(args)
