"""Compare projected counts with measured oil, holding logits and path scores fixed."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from scipy.special import expit
from run import runner, torch, np, SEEDS, ROCKS, threadpool_limits
from aperture import d8redis
from aperture.cohort import BAND, ZONE
from aperture.packets import csv_read, csv_write
if __package__:
    from .component_scores import forest, inputs, roll_up, measure
    from .intervene import select, validate, BASE
else:
    from component_scores import forest, inputs, roll_up, measure
    from intervene import select, validate, BASE


class Capture:
    def __init__(self):
        self.project = d8redis.Redistribute.forward

    def apply(self, z, step, labels):
        """Keep pre-cast logits for the loss identity and stored probabilities for counts."""
        active = labels >= 0
        self.idx = labels.cpu().numpy()[0,0]
        self.scores, self.logits = {}, {}
        tied = torch.where(active, 0, -1).to(labels.dtype)
        for name, partition in (('global',tied), ('branch',labels)):
            ctx = SimpleNamespace()
            out = self.project(ctx,z,step,partition)
            self.scores[name] = out.sigmoid()[0,0].cpu().numpy()[ZONE].astype('f2')
            self.logits[name] = ctx.cache[1].reshape(self.idx.shape)[ZONE]
        free = z+step*active.to(z.device)
        self.scores['free'] = free.sigmoid()[0,0].cpu().numpy()[ZONE].astype('f2')
        self.scores['before'] = z.sigmoid()[0,0].cpu().numpy()[ZONE].astype('f2')
        return out


@torch.inference_mode()
def run(net,cfg,x):
    x = runner.prepare(x,cfg)
    raw = runner.conditioned_prediction(net.network,x,dict(runner.OPTIONS,amp=x.low.is_cuda))['oil']
    x.other = x.other[:,:5].clone()
    z = torch.logit(torch.as_tensor(raw,dtype=torch.float32,device=x.dry.device)[None,None],eps=1.e-6)
    hold = Capture()
    with patch.object(d8redis,'Redistribute',hold):
        net.apply_field(x,z)
    return hold, forest(x)


def errors(T, index, fields, y):
    """Tally absolute count error over successive cuts, including straddling nodes."""
    assert all(a.shape==index.shape==y.shape for a in fields.values())
    keep = index>=0
    member = index[keep]
    link = T.parent
    def count(values=None):
        return np.bincount(member,weights=values,minlength=len(link))
    h = T.level.astype('i8')
    span = h-np.where(link<0,0,h[link])
    masses = count()
    denom = int(masses@h)
    assert (span>0).all() and denom==roll_up(masses.copy(),link)@span
    target = count(y[keep])
    out = dict(pore_sites=len(member),level_sites=denom)
    for tag,q in fields.items():
        err = count(q[keep])-target
        out[tag+'_strata'] = float(np.abs(err).sum())
        nested = np.abs(roll_up(err,link))
        out[tag+'_integrated'] = float(nested@span)
        out[tag+'_roots'] = float(nested[link<0].sum())
    return out


def loss(capture, y):
    """Evaluate the stronger constraint against the global shift on scored sites."""
    ok = capture.idx[ZONE]>=0
    a,b = (capture.logits[name][ok] for name in ('global','branch'))
    shift = b-a
    q = expit(b)
    t = y[ok].astype('f8')
    lg,lb = np.logaddexp(a,0),np.logaddexp(b,0)
    kl = float((q*shift+lg-lb).sum())
    error = float(((t-q)*shift).sum())
    u = float((lg-t*a).sum())
    v = float((lb-t*b).sum())
    assert abs((u-v)-(kl+error))<1.e-7 and kl>=-1.e-7
    return dict(movable=int(ok.sum()),global_loss=u,branch_loss=v,kl=kl,count_term=error)


def single(args,src,seed):
    dest = args.work/src/f'{seed}.csv'
    if dest.is_file():
        assert len(csv_read(dest))==(8 if src=='BC' else 4)
        return
    loc = select(args.models,src,BASE['actual'],seed)
    validate(loc,src,BASE['actual'],seed)
    net,cfg = runner.load_model(loc,args.device)
    runner.runtime(seed)
    rows=[]
    for g,key,band,ref in inputs(args,src):
        cap,T = run(net,cfg,runner.observations(band,args.device,True))
        idx = T.node[BAND:-BAND]
        assert np.array_equal(idx[cap.idx>=0],cap.idx[cap.idx>=0])
        with np.load(ref,allow_pickle=False) as data:
            y = data['ids']>=3
        a = errors(T,idx[ZONE],cap.scores,y)
        b = loss(cap,y)
        bits = measure({k:p>=.5 for k,p in cap.scores.items()},ref)
        rows.append(dict(source=src,target=key.split('_')[0],key=key,gap=g,seed=seed,**a,**b,**bits))
    dest.parent.mkdir(exist_ok=True,parents=True)
    csv_write(dest,rows)
    print(src,seed,len(rows),flush=True)


def verify():
    from aperture.branch import tree
    from scipy.ndimage import label
    rng = np.random.default_rng(177)
    for j in range(32):
        a = rng.integers(0,2+j,(9,11,12),dtype=np.int16)
        y = rng.random(a.shape)<.33
        p = rng.random(a.shape).astype('f2')
        crop = np.s_[1:-1,2:-2,1:-1]
        T = tree(a)
        b = errors(T,T.node[crop],{'q':p[crop]},y[crop])
        actual,total = 0.,0
        for k in range(1,a.max()+1):
            cc = label(a>=k)[0][crop]
            totals = np.bincount(cc.ravel(),weights=(p[crop].astype(float)-y[crop]).ravel())
            delta = float(np.abs(totals[1:]).sum())
            if k==1:
                assert abs(delta-b['q_roots'])<1.e-8
            total += int((cc>0).sum())
            actual += delta
        assert abs(actual-b['q_integrated'])<1.e-8 and total==b['level_sites']
    print('32 cropped forests agree with independent threshold labelling.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models',default='weights/{source}/{seed}')
    ap.add_argument('--fields',type=Path,default=Path('registered'))
    ap.add_argument('--work',type=Path,default=Path('occupancy'))
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    ap.add_argument('--fraction',type=float)
    ap.add_argument('--indices',type=int,nargs='+',choices=range(12),default=list(range(12)))
    ap.add_argument('--sources',nargs='+',choices=ROCKS,default=ROCKS)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    if args.verify:
        return verify()
    if BASE['actual'] not in runner.MODULES:
        runner.MODULES=[*runner.MODULES,BASE['actual']]
    if args.fraction is not None and args.device=='cuda':
        torch.cuda.set_per_process_memory_fraction(args.fraction)
    torch.set_num_threads(2)
    with threadpool_limits(1,user_api='blas'):
        for i in args.indices:
            for source in args.sources:
                single(args,source,SEEDS[i])
        if len(args.sources)==2 and len(args.indices)==12:
            rows=[r for s in ROCKS for n in SEEDS for r in csv_read(args.work/s/f'{n}.csv')]
            assert len(rows)==len({(r['seed'],r['key'],r['gap']) for r in rows})==144
            csv_write(args.work/'occupancy.csv',rows)


if __name__=='__main__':
    main()
