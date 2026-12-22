"""Geometry-based predictors on the same dry field and flanking bands."""
from .d8physical import contour_field, vox
from .cohort import BAND
from .envelope import cached
from .aperture_guide import score
from .packets import check


def predict(x, arms):
    """Return full fields. Apply the evaluation crop in the calling code."""
    check(len(x.low) == 1 and len(set(arms)) == len(arms), 'One volume, distinct methods')
    check(set(arms) <= {'clip', 'law.p0_l100'}, 'Unknown analytical arm')
    dry = vox(x.dry)
    got = {}
    if 'clip' in arms:
        got['clip'] = contour_field(x) * (vox(x.cut(x.dry)) >= .5)
    if 'law.p0_l100' in arms:
        obs = vox(x.observed()).astype('u1')
        check(not obs[BAND:-BAND].any(), 'Unexpected interior label')
        geometry = cached(dry).astype('f4')
        got['law.p0_l100'] = score(geometry, dry, obs, 'p0_l100')[BAND:-BAND]
    return got
