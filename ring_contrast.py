"""Read the fitted neighbourhood rule on the 12 source fields, without any gap targets.

At fixed surrounding oil count, move one unit of oil from the 98-site ring
to the 26-site ring.  The logit increment is affine in the two ring means,
so its minimum is attained at one of four corners.  No network is needed.
"""
from pathlib import Path
import argparse
import csv
from collections import defaultdict
from itertools import product
import math
import numpy as np
from run import runner, torch, threadpool_limits, SEEDS
from aperture.interface import average
from aperture.d8balance import isolated_tensor
from aperture import d8crown


def swap_bounds(a, b, h, k):
    # eta = const + a*u + b*v + h*u*u + k*v*v
    inner, outer = 1./26., 1./98.
    options = []
    for u, v in product((0., 1.-inner), (outer, 1.)):
        exact = inner*(a+h*(2*u+inner))-outer*(b+k*(2*v-outer))
        before = a*u+b*v+h*u*u+k*v*v
        x, y = u+inner, v-outer
        assert math.isclose(exact, a*x+b*y+h*x*x+k*y*y-before, abs_tol=1.e-11)
        options.append(exact)
    return min(options), max(options)


@torch.inference_mode()
def measure(grid, key, gap, coef):
    obs = grid/'test'/('g'+str(gap))/'inputs'/key/'bands.npz'
    x = runner.observations(obs, 'cpu', True, None)
    assert x.gap == gap
    d8crown.prepare(x, {})
    dry = x.dry.float()
    from scipy.ndimage import maximum_filter
    near = torch.from_numpy(maximum_filter(dry.numpy(), (1,1,3,3,3), mode='constant') >= .5)
    eligible = x.cut(near & ~isolated_tensor(x))
    d, r = x.other[:, :2].float().chunk(2, 1)
    z = (dry, d/r.clamp_min(1.), d/5., average(dry, 3, 3))
    slope = torch.full(eligible.shape, float(coef[5]), dtype=torch.float64)
    for j, field in enumerate(z):
        slope.add_(x.cut(field).double(), alpha=float(coef[9+j]))
    lo, hi = (float(fun(slope[eligible])) for fun in (torch.min, torch.max))
    b, h, k = map(float, coef[6:9])
    low = swap_bounds(lo, b, h, k)[0]
    high = swap_bounds(hi, b, h, k)[1]
    return dict(key=key, gap=gap, active=int(eligible.sum()),
                inner_min=lo+min(0., 2*h), inner_max=hi+max(0., 2*h),
                outer_min=b+min(0., 2*k), outer_max=b+max(0., 2*k),
                swap_min=low, swap_max=high)


def contrast(grid, source):
    co = defaultdict(dict)
    with source.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            k = (r['key'], int(r['gap']))
            seed = int(r['seed'])
            assert seed not in co[k]
            co[k][seed] = tuple(float(r['b'+str(i)]) for i in range(13))
    assert len(co) == 12 and {g for key,g in co} == {16,32}
    rows = []
    for (key, gap), fits in sorted(co.items()):
        assert set(fits) == set(SEEDS) and len(set(fits.values())) == 1
        v = measure(grid, key, gap, np.array(next(iter(fits.values()))))
        print(key, gap, 'inner >= %.4f; outer <= %.4f; move >= %.5f'%(
            v['inner_min'], v['outer_max'], v['swap_min']), flush=True)
        rows.append(v)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fields', type=Path, default=Path('registered'))
    cli.add_argument('--results', type=Path, default=Path('results'))
    cli.add_argument('--save', type=Path, help='Write a new CSV instead of checking the supplied table.')
    args = cli.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        data = contrast(args.fields, args.results/'interface_fit.csv')
    if args.save:
        with args.save.open('x', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
    else:
        with (args.results/'ring_contrast.csv').open(encoding='utf-8-sig', newline='') as f:
            for got, want in zip(data, csv.DictReader(f), strict=True):
                assert got['key'] == want['key']
                for field in list(got)[1:]:
                    assert math.isclose(got[field], float(want[field]), abs_tol=1.e-5), field
    print('Smallest logit increase:', min(r['swap_min'] for r in data))


if __name__ == '__main__':
    main()
