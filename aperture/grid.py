"""Nominal and native resolutions used by the registered arrays."""
from __future__ import annotations
import numpy as np
from .packets import ROOT, ROCKS, check, read


PLAN=ROOT/'protocols/bandfill_eight_geometry_01.json'


SPEC=read(PLAN)


PITCH=SPEC['grid_um']


WIDTH=SPEC['context_xy']


CENTRE=(WIDTH-SPEC['eval_xy'])//2


def grid(rock):
    return SPEC['domains'][rock]


def path_id(rock,stack):
    return grid(rock)['id']+'_'+stack


def stack_specs():
    for rock in ROCKS:
        for name,cfg in grid(rock)['subsets'].items():
            yield rock,name,cfg


def native(n,pitch,width):
    return np.rint((width-1)*.5+(np.arange(n)-.5*(n-1))*PITCH/pitch).astype('i4')


def parts():
    for rock,stack,cfg in stack_specs():
        d=grid(rock)
        ny,nx=d['shape_yx']
        y,x=[native(WIDTH,d['native_um'],w) for w in (ny,nx)]
        for role in ('fit','validation','test'):
            for a,b in cfg[role]:
                n=int(np.floor((b-a)*d['native_um']/PITCH))+1 if role=='fit' else 48
                z=a+native(n,d['native_um'],b-a+1)
                check(z[0]>=a and z[-1]<=b and np.all(np.diff(z)>0),'Rounding exceeded limits')
                yield dict(key=f"{path_id(rock,stack)}_{role}_{a}",rock=rock,stack=stack,role=role,
                           extent=[a,b],z=z.tolist(),y=y.tolist(),x=x.tolist())
