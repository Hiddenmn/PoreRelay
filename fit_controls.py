"""Train non-primary checkpoints for the controlled comparisons."""
from argparse import ArgumentParser
from pathlib import Path
from run import ROCKS, SEEDS, runner, threadpool_limits, torch
from intervene import validate
from relay import check_variant

METHODS = {'chain': 'contrast.chain~front', 'kernel': 'kernel.local',
           'dyn': 'arch.dynds', 'skeleton': 'tubular.dynds', 'quadratic': 'pool.p2r10_one',
           'full': 'redis.base_lift~front'}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('models', choices=list(METHODS), nargs='+')
    cli.add_argument('--indices', type=int, nargs='+', choices=range(len(SEEDS)),
                     default=list(range(len(SEEDS))))
    cli.add_argument('--sources', choices=ROCKS, nargs='+', default=ROCKS)
    cli.add_argument('--fields', type=Path, default=Path('registered'))
    cli.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    cli.add_argument('--fraction', type=float)
    cli.add_argument('--list', action='store_true', help='List the training jobs without fitting.')
    args = cli.parse_args()
    if not args.list and args.device=='cuda' and args.fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.fraction)
    torch.set_num_threads(2)
    with threadpool_limits(1, user_api='blas'):
        for model in args.models:
            arm = check_variant('train', METHODS[model])
            for j in args.indices:
                seed = SEEDS[j]
                for source in args.sources:
                    dest = Path(model)/source/str(seed)
                    print(arm, 'repeat', j, 'rock', source, 'output', dest, flush=True)
                    if args.list:
                        continue
                    if not dest.exists():
                        runner.train(args.fields, dest, source, arm=arm, seed=seed, device=args.device)
                    validate(dest, source, arm, seed)


if __name__=='__main__':
    main()
