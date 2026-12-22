"""True ganglion strata are scoring fields and cannot be passed to a predictor."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi


def anchor_groups(y,lo,hi):
    # Within the imputed domain. A through component touches both *observed* faces by a 6-edge.
    lab,n=ndi.label(y)
    hits=np.zeros(n+1,dtype='i1')
    hits[lab[0][lo]]=1
    hits[np.unique(lab[-1][hi])]+=1
    hits[0]=-1
    return lab,hits


def group_scores(lab,hits,m):
    sizes=np.bincount(lab.ravel(),minlength=len(hits))
    correct=np.bincount(lab[m],minlength=len(hits))
    total=sizes[1:].sum()
    out={}
    for k,name in enumerate(['internal','touching','spanning']):
        group=hits==k
        n=sizes[group].sum()
        out.update({name+'_bodies':int(group.sum()),name+'_n':int(n),name+'_hit':int(correct[group].sum()),
                    name+'_pct':100*n/total if total else None,
                    name+'_recall':100*correct[group].sum()/n if n else None})
    return out
