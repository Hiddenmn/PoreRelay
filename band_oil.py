"""Describe the effect of sharing offsets as a function of the *observed* oil fraction."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median
from math import isclose
import numpy as np
from recount_follow import CORE, read, indexed, grouped, iou


def band_fraction(file):
    """Count oil among labelled band voxels within the 160 x 160 scoring footprint."""
    with np.load(file, allow_pickle=False) as z:
        bands = np.stack([z['low'], z['high']])[:, :, 16:-16, 16:-16]
    assert bands.shape == (2, 8, 320, 320) and bands.max() <= 3
    blocks = bands.reshape(2, 4, 2, 160, 2, 160, 2)
    labels = blocks[:, :, 0, :, 0, :, 0]
    assert np.all(blocks == labels[:, :, None, :, None, :, None])
    return 100 * np.count_nonzero(labels == 3) / np.count_nonzero(labels)


def by_oil(fields, folder):
    """The two sources and twelve training seeds for a given field are averaged first."""
    actual = [r for r in read(folder, 'native_rings') if r['arm'] == CORE]
    other = [r for r in read(folder, 'inheritance') if r['variant'] == 'independent']
    ref = indexed(actual, 'split', 'key', 'source', 'seed')
    cmp = indexed(other, 'split', 'key', 'source', 'seed')
    assert len(ref) == 1440 and ref.keys() == cmp.keys()
    for area, n in (('pak', 12), ('diagonal', 48)):
        part = [r for r in other if r['split'] == area]
        cases = grouped(part, 'key')
        assert len(cases) == n and all(len(rr) == 24 for rr in cases.values())
        rates = {k: band_fraction(fields/area/'inputs'/k/'bands.npz') for (k,) in cases}
        cut = median(rates.values())
        assert cut not in rates.values()
        for subset, low in (('lower', True), ('upper', False)):
            block = [r for r in part if (rates[r['key']] < cut) == low]
            assert len(block) == n * 12
            def get(r):
                return ref[area, r['key'], r['source'], r['seed']]
            def change(r):
                return iou(get(r), 'full_') - iou(r, 'final_')
            def pooled(rows, prefix):
                return 100 * sum(int(r[prefix+'hit']) for r in rows) / sum(int(r[prefix+'union']) for r in rows)
            per_field = [mean(change(r) for r in rows) for rows in grouped(block, 'key').values()]
            pooled_change = [pooled([get(r) for r in rows], 'full_') - pooled(rows, 'final_')
                             for rows in grouped(block, 'source', 'seed').values()]
            assert len(per_field) == n//2 and len(pooled_change) == 24
            assert isclose(mean(per_field), mean(map(change, block)), abs_tol=1.e-9)
            # A voxel counted in the union but not the intersection is a false positive or a miss.
            error_drop = mean(int(r['final_union']) - int(r['final_hit'])
                              - int(get(r)['full_union']) + int(get(r)['full_hit']) for r in block)
            yield dict(split=area, median_oil_pct=cut, half=subset, fields=len(per_field),
                       fitted_iou=mean(iou(get(r),'full_') for r in block),
                       independent_iou=mean(iou(r,'final_') for r in block),
                       difference=mean(per_field), pooled_difference=mean(pooled_change),
                       fewer_errors_per_field=error_drop,
                       fields_ahead=sum(d>0 for d in per_field))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--fields', type=Path, default=Path('registered'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    options = parser.parse_args()
    for result in by_oil(options.fields, options.results/'followup'):
        print(result)
