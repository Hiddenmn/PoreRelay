"""Apply a common interface fit to all five starting fields and score the volumes."""
import argparse
from pathlib import Path
from run import runner, torch, np, SEEDS, ROCKS, threadpool_limits
from names import CORE, DYN, TUBE, LOCAL
from aperture import d8crown
from aperture.cohort import ZONE
from aperture.d8balance import isolated_tensor
from aperture.interface import Interface, probability
from aperture.packets import csv_write, csv_read
if __package__:
    from .initialisations import SOURCES, fields
    from .intervene import validate
else:
    from initialisations import SOURCES, fields
    from intervene import validate


ROOTS = {DYN:'dyn', TUBE:'skeleton', LOCAL:'kernel',
         'pool.p2r10_one':'quadratic', CORE:'weights'}
KEEP = ('true','positive','hit','union','oil','centre','quota','ap','precision','recall',
        'linked','real','spurious','shared','pairs','other')


@torch.inference_mode()
def local_field(net, cfg, bands, device):
    x = runner.observations(bands,device,True,None)
    raw = runner.conditioned_prediction(net, runner.prepare(x,cfg),
                    dict(runner.OPTIONS,amp=device=='cuda'))['oil']
    del x
    # Recreate all dry descriptors even when the seed network uses only a subset.
    x = runner.observations(bands,device,True,None)
    d8crown.prepare(x,cfg)
    closed = isolated_tensor(x)
    start = probability(raw,x)
    if cfg['arm']!=CORE:
        start = start.masked_fill(x.cut(closed),start.new_tensor(-7.).sigmoid().item())
    rule = Interface(x,closed)
    assert rule.dim==3
    pred = rule.apply(start,x.gap)[0,0].cpu().numpy()
    return np.ascontiguousarray(pred[ZONE],dtype='f2').astype('f4')


def from_disk(args,src,arm,seed):
    loc = args.root/ROOTS[arm]/src/str(seed)
    validate(loc,src,arm,seed)
    if arm not in runner.MODULES:
        runner.MODULES = [*runner.MODULES,arm]
    net,cfg = runner.load_model(loc,device=args.device)
    runner.runtime(seed)
    return net,cfg


def records(args,src,arm,seed,load):
    dest = args.work/'cases'/arm/src/(str(seed)+'.csv')
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True,parents=True)
        net,cfg = load(args,src,arm,seed)
        assert cfg['arm']==arm and cfg['seed']==seed
        rows = []
        for observation,truth in fields(args.fields,src):
            p = local_field(net,cfg,observation,args.device)
            key = observation.parent.name
            case = runner.case(observation,truth)
            stats,_ = case.evaluate(dict(oil=p),dict(arm=arm,trial='primary'),False)
            rows.append(dict(arm=arm,source=src,target=key.split('_')[0],
                             seed=seed,key=key,gap=p.shape[0],
                             **{k:stats[k] for k in KEEP}))
        csv_write(dest,rows)
        print(arm,src,seed,len(rows),'fields',flush=True)
    rows = csv_read(dest)
    assert len(rows)==(8 if src=='BC' else 4)
    assert all(r['arm']==arm and r['source']==src and int(r['seed'])==seed for r in rows)
    return rows


def main(load=from_disk):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fields',type=Path,default=Path('registered'))
    p.add_argument('--work',type=Path,default=Path('readouts'))
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--fraction',type=float)
    p.add_argument('--indices',type=int,nargs='+',choices=range(len(SEEDS)),default=list(range(len(SEEDS))))
    p.add_argument('--methods',nargs='+',choices=SOURCES,default=list(SOURCES))
    p.add_argument('--sources',nargs='+',choices=ROCKS,default=ROCKS)
    args = p.parse_args()
    if args.fraction is not None and args.device=='cuda':
        torch.cuda.set_per_process_memory_fraction(args.fraction)
    torch.set_num_threads(2)
    rows = []
    with threadpool_limits(1,user_api='blas'):
        for index in args.indices:
            for arm in args.methods:
                for src in args.sources:
                    rows.extend(records(args,src,arm,SEEDS[index],load))
    assert len({(r['arm'],r['gap'],r['seed'],r['key']) for r in rows})==len(rows)
    if len(rows)==len(SEEDS)*len(SOURCES)*12:
        csv_write(args.work/'paired_readouts.csv',rows)
    print(len(rows),'reconstructions with the same per-gap rule.')


if __name__=='__main__':
    main()
