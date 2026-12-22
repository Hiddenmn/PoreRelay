"""Scores and full-support component balances for the covariance contrasts."""
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import nullcontext
from scipy.special import expit
from numba import njit
from run import runner, torch, np, SEEDS, ROCKS
from aperture import d8hierarchy as H, d8crown, d8redis
from aperture.branch import tree
from aperture.exposure import levels
from aperture.interface import Interface
from aperture.d8balance import isolated_tensor
from aperture.packets import csv_read, csv_write
from aperture.cohort import BAND
if __package__:
    from .initialisations import decision, measure
else:
    from initialisations import decision, measure


@njit(cache=True)
def roll_up(sums, parent):
    for j in range(len(parent)):
        p = parent[j]
        if p >= 0:
            sums[p] += sums[j]
    return sums


def forest(x):
    desc = x.other[0,:5].float().cpu().numpy()
    index = levels(desc)
    assert np.array_equal(index,np.rint(.5*(desc[1]+desc[4])*3.).astype('i2'))
    return tree(index)


def inputs(args, source):
    for g in (32, 16):
        d = args.fields/'test'/f'g{g}'
        for path in sorted((d/'inputs').glob('*/bands.npz')):
            name = path.parent.name
            if name.startswith(source+'_'):
                continue
            yield g, name, path, d/'reference'/(name+'.npz')


def geometry(args):
    rows = []
    for src in ROCKS:
        for g, key, path, _ in inputs(args, src):
            x = runner.observations(path, 'cpu', True)
            d8crown.prepare(x, None)
            T = forest(x)
            up, level = T.parent, T.level
            collapsed = H.compress(up, level)
            perm = H.relink(up, level)
            moved = perm != up
            print(key, g, len(up), 'nodes;', int(moved.sum()), 'of', int((up>=0).sum()), 'edges changed')
            rows.append(dict(key=key, gap=g, nodes=len(up), roots=int((up<0).sum()),
                             chain=len(np.unique(level)), perroot=len(collapsed[0]),
                             edges=int((up>=0).sum()), changed=int(moved.sum())))
    assert len(rows) == 12
    csv_write(args.work/'geometry.csv', rows)


class Balance:
    """Evaluate the actual projection in binary64, then at each exported precision."""
    def __init__(self, T):
        self.up = T.parent
        self.node = T.node[BAND:-BAND].ravel()
        self.active = self.node >= 0
        self.n = len(self.up)
        self.stats = {}

    def totals(self, delta):
        scatter = np.bincount(self.node[self.active],weights=delta[self.active],minlength=self.n)
        return roll_up(scatter,self.up)

    def check(self, stage, p, q):
        delta = q.astype('f8').ravel()-p.astype('f8').ravel()
        assert not np.any(delta[~self.movable])
        error = np.abs(self.totals(delta))
        self.stats[stage+'_maximum'] = float(error.max(initial=0))
        self.stats[stage+'_per_voxel'] = float((error/np.maximum(1,self.count)).max(initial=0))

    def apply(self, z, delta, labels):
        indices = labels.cpu().numpy().ravel()
        self.movable = indices>=0
        assert np.array_equal(self.node[self.movable],indices[self.movable])
        ctx = SimpleNamespace()
        # Call the production forward verbatim and retain its pre-cast outputs.
        y = self.forward(ctx,z,delta,labels)
        p,q = ctx.cache[:2]
        self.count = self.totals(np.ones_like(p))
        self.stats['nonempty_components'] = int((self.count>0).sum())
        self.stats['eligible_voxels'] = int(self.movable.sum())
        self.check('f64',expit(p),expit(q))
        a,b = z.sigmoid().cpu().numpy(),y.sigmoid().cpu().numpy()
        self.check('f32',a,b)
        self.check('f16',a.astype('f2'),b.astype('f2'))
        assert self.stats['f64_per_voxel'] < 2.e-10
        return y


@torch.inference_mode()
def infer(net,cfg,x,check,native=False):
    x = runner.prepare(x,cfg)
    z = runner.conditioned_prediction(net.network,x,dict(runner.OPTIONS,amp=x.low.is_cuda))['oil']
    x.other = x.other[:, :5].clone()
    closed = isolated_tensor(x)
    raw = torch.as_tensor(z,dtype=torch.float32,device=x.dry.device)[None,None]
    logit = torch.logit(raw,eps=1.e-6)
    start = logit.masked_fill(x.cut(closed),-7.).sigmoid()
    manager = nullcontext()
    if check:
        observer = Balance(forest(x))
        observer.forward = d8redis.Redistribute.forward
        manager = patch.object(d8redis,'Redistribute',observer)
    with manager:
        q = net.apply_field(x,logit).sigmoid()
    final = Interface(x,closed).apply(q,x.gap)
    maps = {stage:decision(v[0,0].cpu().numpy(),native=native)
            for stage,v in zip(('initial','path','final'),(start,q,final))}
    return maps, observer.stats if check else {}


def score(args, folder, mode, src, seed):
    file = args.work/'scores'/mode/src/f'{seed}.csv'
    if file.is_file():
        assert len(csv_read(file)) == (8 if src=='BC' else 4)
        return
    file.parent.mkdir(parents=True,exist_ok=True)
    net,cfg = runner.load_model(folder,args.device)
    runner.runtime(seed)
    rows = []
    for g,key,band,truth in inputs(args,src):
        x = runner.observations(band,args.device,True)
        maps,balances = infer(net,cfg,x,mode=='actual')
        counts = measure(maps,truth)
        rows.append(dict(variant=mode,source=src,target=key.split('_')[0],gap=g,key=key,
                         seed=seed,**counts,**balances))
        print(mode,src,key,g,seed,round(counts['final_iou'],5),flush=True)
    csv_write(file,rows)


def collect(args):
    rows,errors = [],[]
    for mode in ('actual','chain',*H.CHOICES):
        for src in ROCKS:
            for seed in SEEDS:
                data = csv_read(args.work/'scores'/mode/src/f'{seed}.csv')
                assert len(data)==(8 if src=='BC' else 4)
                for r in data:
                    assert int(r['seed'])==seed and r['variant']==mode and r['source']==src
                    if mode=='actual':
                        key = {k:r[k] for k in ('source','target','key','seed','gap')}
                        names = [k for k in r if k.startswith(('f64_','f32_','f16_')) or
                                 k in ('eligible_voxels','nonempty_components')]
                        errors.append({**key,**{k:r.pop(k) for k in names}})
                    rows.append(r)
    assert len({(r['variant'],r['gap'],r['key'],r['seed']) for r in rows})==720
    assert len(errors)==144
    csv_write(args.work/'covariance.csv',rows)
    csv_write(args.work/'balance.csv',errors)
