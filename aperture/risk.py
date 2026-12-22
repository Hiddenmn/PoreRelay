"""Gaussian quadrature checks for the branch-only reduction in Brier risk.

No CT images, predictions or test-set estimates are inputs to this test.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, roots_hermitenorm


def variance_gain(mean, variance, reachable, order=120):
    """Integrate over the endpoint projection and remaining innovation."""
    nodes, weights = roots_hermitenorm(order)
    weights = weights / weights.sum()
    projection = np.sqrt(variance*reachable)*nodes
    residual = np.sqrt(variance*(1-reachable))*nodes
    response = expit(mean + projection[:, None] + residual[None, :])
    conditional = response @ weights
    prevalence = weights @ conditional
    risk = prevalence * (1-prevalence)
    resolution = weights @ ((conditional-prevalence)**2)
    intrinsic = weights @ (((response-prevalence)**2) @ weights)
    # Optimal risk among functions of the exact measured states.
    remaining = weights @ (conditional*(1-conditional))
    reduced = resolution/risk
    assert abs((risk-remaining)-resolution) < 2.e-14
    assert resolution <= reachable*intrinsic+2.e-12
    assert intrinsic <= variance/(4+variance)*risk+2.e-12
    assert reduced <= reachable*variance/(4+variance)+2.e-12
    return reduced


def verify():
    values = []
    for a in (-6., -3., -1., 0., 1.5, 4.5):
        for v in (.001, .1, .25, .5, 1., 2., 4.5, 9.):
            rates = []
            for r in (0., .001, 1/32, .1, .4, .7, .95, 1.):
                lo, hi = (variance_gain(a, v, r, o) for o in (160, 288))
                assert np.isclose(lo,hi,atol=5.e-9,rtol=0.), (a, v, r, lo, hi)
                values.append((lo, hi))
                rates.append(hi)
            assert np.all(np.diff(rates) >= -1.e-12)
    one=variance_gain(0., 2., 1/32)
    assert 0 < one <= 1/96
    print(len(values),'branch Brier risk bounds; maximum quadrature change',
          max(abs(b-a) for a,b in values),'half-aperture example',one)


if __name__ == '__main__':
    verify()
