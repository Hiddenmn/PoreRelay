"""Isolate count constraints with identical scores, paths, weights and observations.

Run from the extracted code directory. All inference here uses the released
main-model parameters. The training variants in the main tables are separate.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import argparse
from run import SEEDS, ROCKS, runner, torch, np, threadpool_limits
from scipy.special import expit
from aperture import d8redis
from aperture.d8balance import isolated_tensor
from aperture.interface import Interface
from aperture.packets import csv_read, csv_write
if __package__:
    from .component_scores import forest, inputs, roll_up, decision, measure
    from .intervene import select, validate, BASE
else:
    from component_scores import forest, inputs, roll_up, decision, measure
    from intervene import select, validate, BASE


def traffic(up, ix, a, b):
    """TV distance in voxels before/after pooling by strata and by roots."""
    assert a.shape == b.shape == ix.shape and ix.ndim == 1
    delta = expit(b)-expit(a)
    assert np.all(delta[ix<0] == 0)
    active = ix>=0
    drift = np.bincount(ix[active], weights=delta[active], minlength=len(up))
    assert drift.shape == up.shape
    total = float(np.abs(delta).sum()/2)
    strata = float(np.abs(drift).sum()/2)
    pooled = roll_up(drift.copy(), up)
    roots = float(np.abs(pooled[up<0]).sum()/2)
    assert abs(delta.sum())<2.e-10*active.sum()
    assert -1.e-7<=roots<=strata+1.e-7 and strata<=total+1.e-7
    return total, strata, roots, float(delta.sum())


class Hold:
    def __init__(self,T):
        self.T=T
        self.forward=d8redis.Redistribute.forward

    def apply(self,z,g,labels):
        ix = labels.cpu().numpy().ravel().astype('i8')
        tied = torch.where(labels>=0,0,-1).to(labels.dtype)
        self.stats={'eligible':int((ix>=0).sum())}
        self.logits = {}
        for name,index in [('global',tied),('branch',labels)]:
            ctx = SimpleNamespace()
            self.logits[name] = self.forward(ctx,z,g,index)
            p,q = ctx.cache[:2]
            t,h,r,err = traffic(self.T.parent, ix, p, q)
            self.stats.update({name+'_'+k:v for k,v in zip(
                ('total','strata','root','net'),(t,h,r,err))})
        self.logits['free'] = z+g*(labels>=0).to(z.device)
        self.logits['before'] = z
        assert self.stats['branch_strata'] < self.stats['eligible']*1.e-9
        return self.logits['branch']


@torch.inference_mode()
def predict(net,cfg,x):
    x=runner.prepare(x,cfg)
    raw=runner.conditioned_prediction(net.network,x,dict(runner.OPTIONS,amp=x.low.is_cuda))['oil']
    x.other=x.other[:,:5].clone()
    closed=isolated_tensor(x)
    z=torch.logit(torch.as_tensor(raw,dtype=torch.float32,device=x.dry.device)[None,None],eps=1.e-6)
    hold=Hold(forest(x))
    with patch.object(d8redis,'Redistribute',hold):
        reference=net.apply_field(x,z)
    assert torch.equal(reference,hold.logits['branch'])
    rule=Interface(x,closed)
    masks={}
    for name in ('before','branch','global','free'):
        q=hold.logits[name].sigmoid()
        masks[name]=decision(q[0,0].cpu().numpy())
        if name!='before':
            final=rule.apply(q,x.gap)
            masks[name+'_read']=decision(final[0,0].cpu().numpy())
    return masks,hold.stats


def single(args,src,seed):
    target=args.work/src/(str(seed)+'.csv')
    count=8 if src=='BC' else 4
    if target.is_file():
        assert len(csv_read(target))==count
        return
    folder=select(args.models,src,BASE['actual'],seed)
    validate(folder,src,BASE['actual'],seed)
    net,cfg=runner.load_model(folder,args.device)
    runner.runtime(seed)
    rows=[]
    for g,key,band,truth in inputs(args,src):
        x=runner.observations(band,args.device,True)
        masks,details=predict(net,cfg,x)
        rows.append(dict(source=src,target=key.split('_')[0],gap=g,key=key,seed=seed,
                         **details,**measure(masks,truth)))
        print(src,seed,key,g,flush=True)
    assert len(rows)==count
    target.parent.mkdir(exist_ok=True,parents=True)
    csv_write(target,rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fields',type=Path,default=Path('registered'))
    p.add_argument('--work',type=Path,default=Path('traffic'))
    p.add_argument('--models',default='weights/{source}/{seed}')
    p.add_argument('--indices',nargs='+',type=int,choices=range(12),default=list(range(12)))
    p.add_argument('--sources',nargs='+',choices=ROCKS,default=ROCKS)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--fraction',type=float)
    p.add_argument('--collect',action='store_true')
    args=p.parse_args()
    if args.collect:
        rows=[r for src in ROCKS for seed in SEEDS for r in csv_read(args.work/src/(str(seed)+'.csv'))]
        assert len(rows)==len({(r['key'],r['gap'],r['seed']) for r in rows})==144
        csv_write(args.work/'traffic.csv',rows)
        return
    if BASE['actual'] not in runner.MODULES:
        runner.MODULES=[*runner.MODULES,BASE['actual']]
    if args.fraction is not None and args.device=='cuda':
        torch.cuda.set_per_process_memory_fraction(args.fraction)
    torch.set_num_threads(2)
    with threadpool_limits(1,user_api='blas'):
        for i in args.indices:
            for s in args.sources:
                single(args,s,SEEDS[i])


if __name__=='__main__':
    main()
