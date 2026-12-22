"""Assess the shape, not just the strength, of cross-throat transmission."""
from __future__ import annotations
from scipy.special import expit
from .retained import Lattice, evaluate
from .packets import check
from .cohort import BAND


def law(value):
    # 'p0.5_l100_s0.25'
    opt={'p':0.,'l':100.,'s':.25,'d':3.}
    for v in value.split('_'):
        key=v[0]
        check(key in opt,'Unknown setting')
        opt[key]=float(v[1:])
    return opt


def score(geom,dry,observations,value):
    o=law(value)
    v=Lattice(geom,dry,observations,BAND,length=o['l'])
    p,b=evaluate(v,gamma=o['p'],strength=o['s'],decay=o['d'])
    return expit(p.sum(0))
