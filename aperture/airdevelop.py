"""Average precision with exact probability ties."""
from __future__ import annotations
import numpy as np
from .packets import check


def precision_curve(y,p):
    """Exact PR steps with equal-value ties after storage as IEEE binary16."""
    q=np.ascontiguousarray(p,dtype=np.float16)
    check(q.min()>=0 and q.max()<=1,'probabilities')
    index=np.abs(q).view(np.uint16)
    low=0x3c01
    counts=np.bincount(index.ravel(),minlength=low)
    positive=np.bincount(index[y],minlength=low)
    tp=np.cumsum(positive[::-1])[::-1]
    n=np.cumsum(counts[::-1])[::-1]
    recall=tp/max(1,tp[0])
    precision=tp/np.maximum(1,n)
    return 100*np.dot(positive,precision)/max(1,tp[0]),100*tp/np.maximum(1,n+tp[0]-tp)
