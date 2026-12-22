"""Registered input format (z,y,x). Training, observations and labels live separately."""
from pathlib import Path
import numpy as np
import torch
from .packets import read,validated,check
from .cohort import BAND,GAPS,ZONE
from .grid import WIDTH
from .d8data import Bank,DOM,Sample,transfer


def packet(file,**shapes):
    """Validate arrays by dtype, width and depth; no implicit axis conversions."""
    with np.load(file,allow_pickle=False) as data:
        check(set(data.files)==set(shapes),'Unexpected keys in '+str(file))
        values={}
        for key,(z,dtype) in shapes.items():
            a=data[key]
            check(a.dtype==np.dtype(dtype) and a.shape==(z,WIDTH,WIDTH),'Layout: '+key)
            if key=='dry':
                check(np.isfinite(a).all() and a.min()>=0 and a.max()<=1,'Resampled dry mask')
            else:
                check(a.max()<=7,'Invalid phase code')
            values[key]=a
    return values


def fit_bank(folder,rock,use_dry,device='cuda'):
    """Read only fit files belonging to the source. Keep their original order."""
    root=Path(folder)/'fit'/rock
    h=read(root/'index.json')
    check(h['specimen']==rock and h['role']=='fit','Not a source fit bank')
    bank=Bank()
    bank.source=DOM[rock]
    bank.volumes,bank.dry,bank.other={},{},{}
    for r in h['records']:
        z=len(r['z'])
        key=r['key']
        check(key not in bank.volumes and key.startswith(rock+'_'),'Repeated or foreign volume')
        ids=packet(validated(root/r['ids'][0],r['ids'][1]),ids=(z,'u1'))['ids']
        bank.volumes[key]=torch.as_tensor(ids,device=device)
        if use_dry:
            d=packet(validated(root/r['dry'][0],r['dry'][1]),dry=(z,'f2'))['dry']
            bank.dry[key]=torch.as_tensor(d,device=device)
    bank.inputs=sorted(bank.volumes)
    return bank


def observations(path,device='cpu',use_dry=True,shift=None):
    """Read two ordered bands of eight planes and, if needed, the dry volume."""
    from .panelprep import displacement
    with np.load(path,allow_pickle=False) as h:
        check(set(h.files)=={'low','high','gap'},'Expected only two observed label bands and gap length')
        check(h['gap'].shape==() and h['gap'].dtype.kind in 'iu','Expected scalar gap')
        g=int(h['gap'])
        check(g in GAPS,'Unsupported gap length')
        a,b=h['low'],h['high']
        for q in (a,b):
            check(q.dtype==np.uint8 and q.max()<=7 and q.shape==(BAND,WIDTH,WIDTH),'Check end-band type, shape and IDs')
    dry=None
    if use_dry:
        d=packet(Path(path).with_name('dry.npz'),dry=(g+2*BAND,'f2'))['dry']
        if shift:
            d=displacement(d,shift)
        dry=transfer(d,device)
    return Sample(transfer(a,device),transfer(b,device),g,dry)


def case(observation,truth):
    """Never called from the training or prediction functions."""
    from .panelmetrics import Case
    x=observations(observation,device='cpu')
    width=WIDTH-2*ZONE[1].start
    with np.load(truth,allow_pickle=False) as h:
        ids,alt=h['ids'],h['alternate']
        check(ids.shape==alt.shape==(x.gap,width,width),'Scoring field size')
        check(ids.dtype==np.uint8 and ids.min()>0 and ids.max()<=7 and alt.dtype==bool,'Reference format')
    return Case(x,ids,alt)
