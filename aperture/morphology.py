"""Oil-component fidelity on the hidden 3-D block (no end planes appended).
The two directions of segmentation covering penalize splits and merges
without letting a one-voxel island count as much as a full ganglion."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import label
from .packets import check


def quotient(a,b):
    return 100.*float(a)/float(b) if b else None


def area(x):
    """Interface faces within the scored box, excluding its six outer surfaces."""
    return sum(int(np.count_nonzero(np.diff(x,axis=i))) for i in range(3))


def overlap_table(x,y):
    """Non-background x/y intersection counts, including only nonempty pairs."""
    both=(x>0)&(y>0)
    u=int(y.max())+1
    ij,k=np.unique(x[both].astype('i8')*u+y[both],return_counts=True)
    return ij//u,ij%u,k


def sizes(mask):
    x=label(mask)[0]
    return x,np.bincount(x.ravel())


def lump(ref,rs,mask,code=None):
    pred,ps=sizes(mask) if code is None else code
    a,b,n=overlap_table(ref,pred)
    u=rs[a]+ps[b]-n
    ratio=n/u
    rbest=np.zeros(len(rs))
    pbest=np.zeros(len(ps))
    np.maximum.at(rbest,a,ratio)
    np.maximum.at(pbest,b,ratio)
    good=2*n>u
    check(len(set(a[good]))==len(set(b[good]))==int(good.sum()),'IoU > 0.5 implies a partial matching.')
    hit=int(np.count_nonzero(good))
    nr=len(rs)-1
    npred=len(ps)-1
    s=int(rs[1:].sum())
    t=int(ps[1:].sum())
    loss1=quotient(np.dot(rbest,rs),s)
    loss2=quotient(np.dot(pbest,ps),t)
    return dict(n_body=nr,n_output=npred,strict_match=hit,instance_f=quotient(2*hit,nr+npred),
                ref_cover=loss1,pred_cover=loss2,
                coverage=quotient(np.dot(rbest,rs)+np.dot(pbest,ps),s+t),
                captured=quotient(rs[a[good]].sum(),s),paid=quotient(ps[b[good]].sum(),t),
                biggest_ref=quotient(rs[1:].max(),s) if nr else None,
                biggest_pred=quotient(ps[1:].max(),t) if npred else None,
                tiny_ref=int((rs[1:]<=8).sum()),tiny_pred=int((ps[1:]<=8).sum()),
                with_contact=int(len(set(b))),zero_contact=int(npred-len(set(b))))


def routewise(ref,mask):
    """Correctly occupied voxel pairs also sharing a path; unordered pairs without replacement."""
    a,b,n=overlap_table(ref,mask)
    def choose2(v):
        t=v.astype('i8')
        return int(np.sum(t*(t-1))//2)
    positive=choose2(np.bincount(ref.ravel())[1:])
    forecast=choose2(np.bincount(mask.ravel())[1:])
    both=choose2(n)
    return dict(pair_recall=quotient(both,positive),pair_precision=quotient(both,forecast),
                pair_dice=quotient(2*both,positive+forecast))
