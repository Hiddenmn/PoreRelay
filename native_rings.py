"""Effect of duplicate sites and unlabelled observations on the dolomite readout."""
import argparse
from pathlib import Path
from unittest.mock import patch
from run import runner, torch, np, SEEDS, ROCKS, threadpool_limits
from names import CORE, LOCAL
from torch.nn import functional as F
from aperture import interface, d8crown
from aperture.interface import average, Interface, probability
from aperture.cohort import BAND
from aperture.d8balance import isolated_tensor
from aperture.packets import csv_read, csv_write
if __package__:
    from .initialisations import decision, measure_native
    from .intervene import select, validate
else:
    from initialisations import decision, measure_native
    from intervene import select, validate


def without_block(x, dim=3):
    """Subtract the full co-located 2^3 block, including the centre."""
    assert dim == 3 and all(i%2==0 for i in x.shape[-3:])
    small = average(x,3,3)*27
    block = F.interpolate(F.avg_pool3d(x,2,2),scale_factor=2,mode='nearest')*8
    return ((small-block)/19.).clamp_(0,1), ((average(x,5,3)*125-small)/98.).clamp_(0,1)


def exclude_zeros(missing):
    """Exclude only unknown codes in measured planes, not predictions or padding."""
    a = average(missing,3,3)*27
    b = average(missing,5,3)*125
    inner = (26-(a-missing).round()).clamp_min_(1.)
    outer = (98-(b-a).round()).clamp_min_(1.)

    def valid(x,dim=3):
        assert dim == 3
        u = average(x,3,3)*27
        v = average(x,5,3)*125
        return ((u-x)/inner).clamp_(0,1), ((v-u)/outer).clamp_(0,1)
    return valid


def verify(device):
    rng = np.random.default_rng(84)
    grid = rng.random((10,10,10)).astype('f4')
    missing = (rng.uniform(size=grid.shape)<.16).astype('f4')
    grid[missing>0]=0
    x,mask = [torch.from_numpy(m).to(device)[None,None] for m in (grid,missing)]
    for i, op in enumerate((without_block,exclude_zeros(mask))):
        a,b = [q[0,0].cpu().numpy() for q in op(x)]
        for pos in np.ndindex(grid.shape):
            raw = np.asarray(pos)
            low,high = [],[]
            for j in np.ndindex(5,5,5):
                offset = np.asarray(j)-2
                p = raw+offset
                if not offset.any() or (i==0 and np.all(p//2==raw//2)):
                    continue
                inside = bool(np.all((p>=0)&(p<grid.shape)))
                if inside and i==1 and missing[tuple(p)]:
                    continue
                (low if abs(offset).max()==1 else high).append(grid[tuple(p)] if inside else 0.)
            assert len(low)==19 and len(high)==98 if i==0 else len(low)<=26 and len(high)<=98
            assert abs(a[pos]-sum(low)/max(1,len(low)))<2.e-6
            assert abs(b[pos]-sum(high)/max(1,len(high)))<2.e-6
    print('Two neighbourhoods, 1000 neighbourhood centres per contrast: passed.')


@torch.inference_mode()
def forecast(net,cfg,path,device):
    x = runner.observations(path,device,True)
    raw = runner.conditioned_prediction(net,runner.prepare(x,cfg),dict(runner.OPTIONS,amp=device=='cuda'))['oil']
    del x
    x = runner.observations(path,device,True)
    d8crown.prepare(x,cfg)
    closed = isolated_tensor(x)
    q = probability(raw,x)
    if cfg['arm'] != CORE:
        assert cfg['arm']==LOCAL
        q = q.masked_fill(x.cut(closed),torch.sigmoid(q.new_tensor(-7.)).item())
    observed = x.observed()
    for band in (x.low,x.high):
        unique = band[:,:,::2,::2,::2].float()
        assert torch.equal(F.interpolate(unique,scale_factor=2,mode='nearest'),band.float())
    missing = (observed==0).float()
    x.cut(missing).zero_()
    n = int(missing.sum().item())
    masks = dict(raw=decision(raw,True),start=decision(q[0,0].cpu().numpy(),True))
    coeff = dict(zeros=n)
    for kind,rule in (('full',interface.rings),('exclude',without_block),('valid',exclude_zeros(missing))):
        if kind=='valid' and n==0:
            masks[kind] = masks['full']
            for i in range(13):coeff[kind+'_b'+str(i)] = coeff['full_b'+str(i)]
            continue
        # Single-process scope: the fit and every update use exactly the same rule.
        with patch.object(interface,'rings',rule):
            local = Interface(x,closed)
            assert local.dim==3 and local.beta.numel()==13
            y = local.apply(q,x.gap)
        masks[kind] = decision(y[0,0].cpu().numpy(),True)
        coeff.update({kind+'_b'+str(i):v for i,v in enumerate(local.beta.cpu().tolist())})
    return masks,coeff


def loader(args,src,arm,seed):
    if arm not in runner.MODULES:
        runner.MODULES = [*runner.MODULES,arm]
    p = select(args.models if arm==CORE else args.kernel,src,arm,seed)
    validate(p,src,arm,seed)
    net,cfg = runner.load_model(p,args.device)
    runner.runtime(seed)
    return net,cfg


def evaluate(args,src,arm,seed,load):
    loc = args.work/'fields'/arm/src/str(seed)
    loc.mkdir(exist_ok=True,parents=True)
    net = None
    for split in args.split:
        d = args.fields/split
        files = sorted((d/'inputs').glob('*/bands.npz'))
        assert len(files)==(48 if split=='diagonal' else 12)
        for f in files:
            name = f.parent.name
            dest = loc/(name+'.csv')
            if dest.is_file():
                continue
            if net is None:
                net,cfg = load(args,src,arm,seed)
                assert cfg['arm']==arm and cfg['seed']==seed
            masks,info = forecast(net,cfg,f,args.device)
            with np.load(d/'reference'/(name+'.npz'),allow_pickle=False) as r:
                y = r['oil'].astype(bool)
                valid = r['valid'].astype(bool) if 'valid' in r else np.ones_like(y)
            row = dict(split=split,key=name,source=src,seed=seed,arm=arm,
                       valid_voxels=int(valid.sum()),**measure_native(masks,f,y,valid),**info)
            csv_write(dest,[row])
            print(arm,src,seed,split,name,*(round(row[m+'_iou'],3) for m in masks),flush=True)


def collect(args):
    rows = []
    for j in range(12):
        for arm in (CORE,LOCAL):
            for src in ROCKS:
                seed = SEEDS[j]
                dest = args.work/'fields'/arm/src/str(seed)
                part = [r for f in sorted(dest.glob('*.csv')) for r in csv_read(f)]
                assert len({r['key'] for r in part}) == len(part) == 60
                assert all(r['source']==src and r['arm']==arm and int(r['seed'])==seed for r in part)
                rows.extend(part)
    assert len(rows)==2880
    csv_write(args.work/'native_rings.csv',rows)


def main(load=loader):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('verify','score','collect'))
    p.add_argument('--fields',type=Path,default=Path('registered'))
    p.add_argument('--work',type=Path,default=Path('native'))
    p.add_argument('--models',default='weights/{source}/{seed}')
    p.add_argument('--kernel',default='kernel/{source}/{seed}')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--fraction',type=float)
    p.add_argument('--indices',nargs='+',type=int,choices=range(12),default=list(range(12)))
    p.add_argument('--sources',nargs='+',choices=ROCKS,default=ROCKS)
    p.add_argument('--methods',nargs='+',choices=(CORE,LOCAL),default=[CORE,LOCAL])
    p.add_argument('--split',nargs='+',choices=('pak','diagonal'),default=['pak','diagonal'])
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.device=='cuda' and args.fraction:
        torch.cuda.set_per_process_memory_fraction(args.fraction)
    with threadpool_limits(1,user_api='blas'):
        if args.action == 'verify':return verify(args.device)
        if args.action == 'collect':return collect(args)
        for j in args.indices:
            for arm in args.methods:
                for source in args.sources:
                    evaluate(args,source,arm,SEEDS[j],load)


if __name__=='__main__':
    main()
