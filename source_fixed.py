"""Compare fitting the interface on the source and fitting it on the end bands."""
import argparse
from pathlib import Path
from run import SEEDS, ROCKS, runner, torch, np, read, threadpool_limits
from torch.nn import functional as F
from aperture.d8crown import cached
from aperture.d8balance import isolated, isolated_tensor
from aperture.cohort import ZONE
from aperture.interface import Interface, rings, average
from aperture.packets import csv_read, csv_write
from names import CORE
if __package__:
    from .body_support import census
    from .intervene import select, validate
    from .component_scores import inputs
else:
    from body_support import census
    from intervene import select, validate
    from component_scores import inputs


def features(dry, desc):
    d,r = desc[:,:2].float().chunk(2,1)
    return dry, d/r.clamp_min(1.), d/5., average(dry,3,3)


def source_batches(fields, source, device, block=8):
    """Tile the training observations in z. Two halo planes give exact rings."""
    bank = runner.fit_bank(fields,source,True,'cpu')
    for key in bank.inputs:
        ids = bank.volumes[key].numpy()
        d = bank.dry[key].numpy()
        geo = cached(d)[:2].copy()
        closed = isolated(d,ids)
        for i in range(2,len(d)-2,block):
            z = slice(i-2,min(len(d),i+block+2))
            dry = torch.as_tensor(d[z],device=device,dtype=torch.float32)[None,None]
            local = torch.as_tensor(geo[:,z],device=device,dtype=torch.float32)[None]
            domain = (F.max_pool3d(dry,3,1,1)>=.5) & ~torch.as_tensor(closed[z],device=device)[None,None]
            obs = torch.as_tensor(ids[z],device=device)[None,None]
            valid = obs>0
            within = F.avg_pool3d(valid.any((-1,-2),keepdim=True).float(),(5,1,1),1,(2,0,0))>.99
            learn = domain & valid & within
            oil = (obs>=3).float()
            u,v = rings(oil)
            a,b = u[learn],v[learn]
            if a.numel()==0:
                continue
            h = [f[learn] for f in features(dry, local)]
            X = torch.stack([torch.ones_like(a),*h,a,b,a*a,b*b,*(a*f for f in h)])
            yield X.contiguous().cpu(), oil[learn].cpu()


def pooled(samples, device):
    """Sum scores and curvature before each step; one shared ridge penalty."""
    w = torch.zeros(13,dtype=torch.float64,device=device)
    for _ in range(7):
        g = -w
        H = torch.eye(len(w),device=device,dtype=w.dtype)
        for f,t in samples:
            X,y = (k.to(device=device,dtype=w.dtype) for k in (f,t))
            p = (X.T@w).sigmoid()
            v = (p*(1.-p)).clamp_min_(.005)
            g += X@(y-p)
            H += (X*v)@X.T
        w = w + torch.linalg.solve(H,g)
    return w.float()


@torch.inference_mode()
def fit(args):
    rows = []
    for src in ROCKS:
        samples = list(source_batches(args.fields,src,args.device))
        k = sum(len(y) for _,y in samples)
        coef = pooled(samples,args.device).tolist()
        assert len(coef)==13 and np.isfinite(coef).all()
        rows.append(dict(source=src,n=k,**{'b'+str(j):v for j,v in enumerate(coef)}))
        print(src, k, 'centres;', len(samples), 'batches;', np.round(coef,4),flush=True)
        del samples
    csv_write(args.work/'source_coefficients.csv', rows)


def summarize(case, p):
    fields = ('true','positive','hit','union','oil','ap','real','linked','spurious','missed')
    report,_ = case.evaluate(dict(oil=p),dict(arm=CORE,trial='primary'),False)
    return {k:report[k] for k in fields}


@torch.inference_mode()
def compare(args, net, cfg, src, seed, beta):
    rows,bodies = [],[]
    for g,key,path,truth in inputs(args,src):
        if g != 32:
            continue
        x = runner.observations(path,args.device,True)
        raw = runner.conditioned_prediction(net,runner.prepare(x,cfg),
                          dict(runner.OPTIONS,amp=args.device=='cuda'))['oil']
        p = torch.as_tensor(raw,dtype=torch.float32,device=args.device)[None,None]
        x.other = x.other[:,:5].clone()
        closed = isolated_tensor(x)
        local = Interface(x,closed)
        assert local.dim==3
        fitted = local.apply(p,g)
        # Both masks have the same update domain, fields and neighbourhoods.
        local.set_coefficients(beta,features(x.dry.float(),x.other),x)
        fixed = local.apply(p,g)
        methods = dict(path=p, local=fitted, sourcefit=fixed)
        fields = {k:np.ascontiguousarray(v[0,0].cpu().numpy()[ZONE],dtype='f2').astype('f4')
                  for k,v in methods.items()}
        index = dict(key=key,source=src,target=key.split('_')[0],gap=g,seed=seed)
        assert index['target'] != src
        case = runner.case(path,truth)
        for name,field in fields.items():
            rows.append(dict(**index,condition=name,**summarize(case,field)))
        bodies.extend(dict(**index,**b) for b in census(path,truth,fields))
        print(src,seed,key,'IoU: path, local, source',*(round(r['oil'],4) for r in rows[-3:]),flush=True)
    return rows,bodies


def score(args):
    coeff = {r['source']:[float(r['b'+str(j)]) for j in range(13)]
             for r in csv_read(args.work/'source_coefficients.csv')}
    if CORE not in runner.MODULES:
        runner.MODULES = [*runner.MODULES, CORE]
    for j in args.indices:
        for src in ROCKS:
            seed = SEEDS[j]
            dest = args.work/'scores'/src/str(seed)
            files = [dest/'sourcefit.csv',dest/'bodies.csv']
            if all(f.is_file() for f in files):
                continue
            dest.mkdir(parents=True,exist_ok=True)
            folder = select(args.models,src,CORE,seed)
            validate(folder,src,CORE,seed)
            net,cfg = runner.load_model(folder,args.device)
            runner.runtime(seed)
            beta = torch.tensor(coeff[src],device=args.device,dtype=torch.float32)
            for f,rows in zip(files,compare(args,net,cfg,src,seed,beta)):
                if not f.exists():
                    csv_write(f,rows)


def collect(args):
    for what in ('sourcefit','bodies'):
        rows = []
        for src in ROCKS:
            for seed in SEEDS:
                path = args.work/'scores'/src/str(seed)/(what+'.csv')
                data = csv_read(path)
                assert all(int(r['seed'])==seed and r['source']==src and r['target']!=src for r in data)
                rows.extend(data)
        assert len({(r['seed'],r['key']) for r in rows})==72
        if what=='sourcefit':
            assert len(rows)==216
        csv_write(args.work/(what+'.csv'),rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['fit','score','collect'])
    ap.add_argument('--fields',type=Path,default=Path('registered'))
    ap.add_argument('--models',default='weights/{source}/{seed}')
    ap.add_argument('--work',type=Path,default=Path('coefficients'))
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    ap.add_argument('--indices',type=int,nargs='+',choices=range(12),default=list(range(12)))
    ap.add_argument('--fraction',type=float)
    args = ap.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    if args.fraction is not None and args.device=='cuda':
        torch.cuda.set_per_process_memory_fraction(args.fraction)
    torch.set_num_threads(2)
    with threadpool_limits(1,user_api='blas'):
        dict(fit=fit,score=score,collect=collect)[args.action](args)
