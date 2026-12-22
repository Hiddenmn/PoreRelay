"""Controlled refits of the initialization. See Interventions.md."""
import argparse
from pathlib import Path
import time
from run import SEEDS, ROCKS, runner, torch, np, read, write, digest, threadpool_limits
from aperture import d8hierarchy
from aperture.packets import csv_write

MODES = d8hierarchy.CHOICES
BASE = {'actual':'redis.trend_lift', 'chain':'contrast.chain',
        **{key:'hierarchy.'+key for key in MODES}}


def select(path, source, arm, seed):
    """Model roots can be distinct for the single-chain and main models."""
    return Path(str(path).format(source=source, arm=arm, seed=seed))


def folder(args, mode, source, seed):
    if mode in ('actual', 'chain'):
        root = args.models if mode == 'actual' else args.chain
        return select(root, source, BASE[mode], seed)
    return args.work/'fits'/mode/source/str(seed)


def validate(folder, src, arm, seed):
    model = read(folder/'model.json')
    assert model['settings'] == runner.config(arm, seed) and model['source'] == src
    assert model['state'] == digest(folder/'net.pt')
    if arm.startswith('hierarchy.'):
        assert read(folder/'operator.json')['hierarchy'] == digest(d8hierarchy.__file__)
        assert model['draws'] == digest(folder/'draws.json')
        assert model['history'] == digest(folder/'history.csv')
    return model


def train(args, mode, src, seed):
    arm = BASE[mode]
    base = validate(folder(args, 'actual', src, seed), src, BASE['actual'], seed)
    dest = folder(args, mode, src, seed)
    if not dest.exists():
        t = time.monotonic()
        print(time.strftime('%H:%M:%S'), 'Begin', mode, src, seed, flush=True)
        runner.train(args.fields, dest, src, arm=arm, seed=seed, device=args.device)
        write(dest/'operator.json', {'hierarchy':digest(d8hierarchy.__file__)})
        print(time.strftime('%H:%M:%S'), 'Fit', mode, src, seed, round(time.monotonic()-t,1), 's', flush=True)
    other = validate(dest, src, arm, seed)
    assert other['draws'] == base['draws'] and other['fit'] == base['fit']
    assert other['settings'] == base['settings'] | dict(arm=arm)


def report(f):
    return f.exists() and f.is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['train', 'score', 'collect', 'structure'])
    parser.add_argument('--fields', type=Path, default=Path('registered'))
    parser.add_argument('--models', default='weights/{source}/{seed}')
    parser.add_argument('--chain', default='chain/{source}/{seed}')
    parser.add_argument('--work', type=Path, default=Path('interventions'))
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    parser.add_argument('--fraction', type=float)
    parser.add_argument('--indices', nargs='+', type=int, default=list(range(12)), choices=range(12))
    parser.add_argument('--modes', nargs='+', choices=BASE)
    parser.add_argument('--sources', nargs='+', choices=ROCKS, default=ROCKS)
    args = parser.parse_args()
    if args.modes is None:
        args.modes = MODES if args.action=='train' else list(BASE)
    if args.action == 'train':
        assert set(args.modes) <= set(MODES)
    args.work.mkdir(exist_ok=True, parents=True)
    assert len(SEEDS) == 12
    for method in BASE.values():
        if method not in runner.MODULES:
            runner.MODULES = [*runner.MODULES, method]
    torch.set_num_threads(2)
    with threadpool_limits(1, user_api='blas'):
        if args.action != 'train':
            if __package__:
                from .component_scores import score, geometry, collect
            else:
                from component_scores import score, geometry, collect
            if args.action == 'structure':
                return geometry(args)
            if args.action == 'collect':
                return collect(args)
        if args.fraction is not None and args.device == 'cuda':
            torch.cuda.set_per_process_memory_fraction(args.fraction)
        for index in args.indices:
            seed = SEEDS[index]
            for mode in args.modes:
                for src in args.sources:
                    if args.action == 'train':
                        train(args, mode, src, seed)
                    else:
                        loc = folder(args, mode, src, seed)
                        info = validate(loc, src, BASE[mode], seed)
                        if mode != 'actual':
                            base = validate(folder(args,'actual',src,seed),src,BASE['actual'],seed)
                            assert info['draws'] == base['draws'] and info['fit'] == base['fit']
                        score(args, loc, mode, src, seed)
    print('Complete:', args.action, args.modes, len(args.sources)*len(args.indices), 'source/seed pairs.')


if __name__ == '__main__':
    main()
