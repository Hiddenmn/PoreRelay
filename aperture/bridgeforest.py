"""Axially resolved aperture kernels.

Cov[(x,z),(y,t)] = bottleneck(x,y) * exp(-abs(clamp(z)-clamp(t))/length) / noise.
Coordinates in illuminated bands are clamped to their inner faces. Axis
variation is integrated out exactly using a two-state Gaussian Markov
boundary calculation on each innovation of the aperture forest."""
from __future__ import annotations
import numpy as np


def coeff(n,band,ell):
    assert ell>0 and n>2*band
    w=n-2*band+1.
    t=np.clip(np.arange(n)-band+1.,0.,w)
    rho=np.exp(-w/ell)
    r=np.sinh(t/ell)/np.sinh(w/ell)
    return rho,r[::-1].copy(),r
