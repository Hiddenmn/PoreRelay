"""Fixed translation of the dry reference, without changing phase labels."""
from __future__ import annotations
import numpy as np


SHIFTS={k:(d,z) for d,s in enumerate('zyx') for k,z in ((s+'m',-1),(s+'p',1))}
def displacement(x,tag):
    """A one-site shift of the registered dry image only. Replicate at array edges."""
    if tag not in SHIFTS:
        return x
    axis,step=SHIFTS[tag]
    n=x.shape[axis]
    return np.take(x,np.clip(np.arange(n)-step,0,n-1),axis=axis)
