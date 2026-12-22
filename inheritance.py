"""Do the two limits of branch inheritance carry over to dolomite?"""
import argparse
from pathlib import Path
from run import runner, torch, np, SEEDS, ROCKS, threadpool_limits
from aperture.packets import csv_read, csv_write
if __package__:
    from .initialisations import measure_native
    from .intervene import select, validate
    from .component_scores import infer
else:
    from initialisations import measure_native
    from intervene import select, validate
    from component_scores import infer

ARMS = {'independent':'hierarchy.independent', 'full':'redis.base_lift',
        'actual':'redis.trend_lift'}
SPLITS = {'pak':12, 'diagonal':48}


def model(args, mode, src, seed):
    name = ARMS[mode]
    base = select(args.models,src,ARMS['actual'],seed)
    root = select(getattr(args,mode) if mode!='actual' else args.models,src,name,seed)
    a = validate(base,src,ARMS['actual'],seed)
    b = validate(root,src,name,seed)
    assert b['draws']==a['draws'] and b['fit']==a['fit']
    assert b['settings']==a['settings'] | {'arm':name}
    net,cfg = runner.load_model(root,args.device)
    runner.runtime(seed)
    return net,cfg


def estimate(args, mode, src, seed):
    directory = args.work/mode/src/str(seed)
    directory.mkdir(parents=True,exist_ok=True)
    net = None
    for area in args.split:
        home = args.fields/area
        files = sorted((home/'inputs').glob('*/bands.npz'))
        assert len(files)==SPLITS[area]
        for path in files[:args.limit]:
            name = path.parent.name
            out = directory/(name+'.csv')
            if out.exists():
                row, = csv_read(out)
                assert (row['variant'],row['source'],int(row['seed']),row['split'],row['key']) == (mode,src,seed,area,name)
                continue
            if net is None:
                net,cfg = model(args,mode,src,seed)
            obs = runner.observations(path,args.device,True)
            stages,_ = infer(net,cfg,obs,False,native=True)
            with np.load(home/'reference'/(name+'.npz'),allow_pickle=False) as data:
                y = data['oil'].astype(bool)
                ok = data['valid'].astype(bool) if 'valid' in data else np.ones_like(y)
            values = measure_native(stages,path,y,ok)
            row = dict(split=area,key=name,source=src,seed=seed,variant=mode,
                       valid_voxels=int(ok.sum()),**values)
            csv_write(out,[row])
            print(mode,area,src,seed,name,round(values['final_iou'],4),flush=True)
            del obs


def collect(args):
    rows = []
    for mode in ('independent','full'):
        for src in ROCKS:
            for seed in SEEDS:
                where=args.work/mode/src/str(seed)
                part=[r for f in sorted(where.glob('*.csv')) for r in csv_read(f)]
                assert all(r['source']==src and r['variant']==mode and int(r['seed'])==seed for r in part)
                for area,n in SPLITS.items():
                    assert len({x['key'] for x in part if x['split']==area}) == n
                assert len(part)==sum(SPLITS.values())
                rows.extend(part)
    assert len(rows)==2880
    csv_write(args.work/'inheritance.csv',rows)
    print(len(rows),'dolomite fields for the two inheritance limits.')


def parameters(args):
    """Show how the fitted offsets depend on the aperture ratio."""
    both = []
    for src in ROCKS:
        rows = []
        for seed in SEEDS:
            path = select(args.models,src,ARMS['actual'],seed)
            validate(path,src,ARMS['actual'],seed)
            state = torch.load(path/'net.pt',map_location='cpu',weights_only=True)
            exponent,scale = (1.5*state['network.shape'].tanh()).exp().tolist()
            gamma = 2*exponent
            gain = state['scale'].tanh().exp().item()
            rows.append([gamma,.25*scale,.5**gamma,.9**gamma,gain])
        both.extend(rows)
        print(src,'gamma, variance scale, retention at ratios 0.5 and 0.9, path gain')
        print('Min, median and max:',np.percentile(rows,[0,50,100],axis=0))
    print('Across both sources:',np.percentile(both,[0,50,100],axis=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('score','collect','parameters'))
    p.add_argument('--fields',type=Path,default=Path('registered'))
    p.add_argument('--models',default='weights/{source}/{seed}')
    p.add_argument('--independent',default='interventions/fits/independent/{source}/{seed}')
    p.add_argument('--full',default='full/{source}/{seed}')
    p.add_argument('--work',type=Path,default=Path('inheritance'))
    p.add_argument('--modes',nargs='+',choices=ARMS,default=['independent','full'])
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--sources',choices=ROCKS,nargs='+',default=ROCKS)
    p.add_argument('--indices',type=int,nargs='+',choices=range(12),default=list(range(12)))
    p.add_argument('--split',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--fraction',type=float)
    p.add_argument('--limit',type=int,help='Restrict the number of fields per split for an example.')
    args=p.parse_args()
    if args.action=='collect':
        return collect(args)
    for m in ARMS.values():
        if m not in runner.MODULES:
            runner.MODULES = [*runner.MODULES,m]
    if args.action=='parameters':
        return parameters(args)
    torch.set_num_threads(2)
    if args.fraction is not None and args.device=='cuda':
        torch.cuda.set_per_process_memory_fraction(args.fraction)
    with threadpool_limits(1,user_api='blas'):
        for j in args.indices:
            for k in args.modes:
                for src in args.sources:
                    estimate(args,k,src,SEEDS[j])


if __name__=='__main__':
    main()
