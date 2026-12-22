"""Resolve a hard-mask improvement into changes of precision, recall and score order.

The tie bounds refer to strict orderings of the stored scores, not to AP
computed with a tied block as one step. They require no model fitting.
"""
import numpy as np
from functools import lru_cache

@lru_cache(maxsize=2)
def harmonic(n):
    h=np.empty(n+1,dtype='f8')
    h[0]=0.
    h[1:]=np.arange(1,n+1,dtype='f8')
    np.reciprocal(h[1:],out=h[1:])
    np.cumsum(h[1:],out=h[1:])
    return h

def trace(y,p):
    """Input: a boolean reference and a scalar score field in [0,1]."""
    assert y.dtype==bool and y.shape==p.shape and y.size>0
    values=np.abs(np.ascontiguousarray(p,dtype=np.float16))
    assert np.isfinite(values).all() and np.max(values)<=1 and np.min(p)>=0
    codes=values.view(np.uint16)
    total=np.bincount(codes.ravel(),minlength=0x3c01)[::-1]
    oil=np.bincount(codes[y],minlength=0x3c01)[::-1]
    count=total.cumsum()
    tp=oil.cumsum()
    fp=count-tp
    n=tp[-1]
    assert n and count[-1]==y.size
    h=harmonic(y.size)
    # In a block with m positives and b preceding false positives,
    # precision on the j-th positive in positions i+1,...,i+m is 1-b/(i+j).
    first=count-total
    last=count-oil
    def bound(pre):
        missing=pre-(tp-oil)
        return 100*(1.-np.dot(missing,h[pre+oil]-h[pre])/n)
    low=bound(last)
    high=bound(first)
    assert -1.e-7<=low<=high+1.e-7 and high<=100.000001
    val=100*oil*(tp/np.maximum(count,1))/n
    k=0x3c00-0x3800
    assert np.float16(.5).view('u2')==0x3800
    above=val[:k+1].sum()
    below=val[k+1:].sum()
    return dict(oil=100*tp[k]/(n+fp[k]),precision=100*tp[k]/max(1,count[k]),
                recall=100*tp[k]/n,ap=above+below,above=above,below=below,low=low,high=high,
                top_share=100*tp[0]/n,top_precision=100*tp[0]/max(1,count[0]),
                top_voxels=int(count[0]),top_oil=int(tp[0]),n_oil=int(n))

def check():
    """Compare to brute force on all strict orderings on small tied examples."""
    from itertools import groupby,permutations,product
    for p in [[0,.5,.5,.6,.6,1,1],[.3]*6,[.1,.2,.3,.4,.5,.6],[0,.5,1]]:
        a=np.array(p,dtype='f2')
        for mask in product((False,True),repeat=len(p)):
            y=np.array(mask)
            if not y.any():continue
            r=trace(y,a)
            groups=[tuple(g) for _,g in groupby(np.argsort(-a),key=lambda i:a[i])]
            arrangements=product(*(set(permutations(y[list(g)])) for g in groups))
            hits=np.array([sum(v,()) for v in arrangements],dtype=float)
            ap=100*((hits.cumsum(axis=1)/np.arange(1,len(p)+1))*hits).sum(axis=1)/y.sum()
            np.testing.assert_allclose([ap.min(),ap.max()],[r['low'],r['high']],atol=1.e-9)
            ordinary=sum((y&(a>=z)).sum()/(a>=z).sum() for z in a[y])*100/y.sum()
            np.testing.assert_allclose(ordinary,r['ap'],atol=1.e-9)
    print('Tied blocks and threshold summaries passed.')

if __name__=='__main__':check()
