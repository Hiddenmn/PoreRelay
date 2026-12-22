"""Size-normalized graph conductance of labelled oil in a missing slab, not permeability."""
from __future__ import annotations
from threadpoolctl import threadpool_limits
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, spsolve
from .packets import check
from .d8reach import anchor_groups


def graph(oil,lo,hi):
    """Unit conductance on face-sharing occupied voxels; potentials 1 and 0 on the two actual faces."""
    check(oil.ndim==3 and oil.shape[1:]==lo.shape==hi.shape and all(
          w.dtype==bool for w in [oil,lo,hi]),'Need aligned Boolean occupancy fields')
    lab,contact=anchor_groups(oil,lo,hi)
    active=contact[lab]==2
    n=int(active.sum())
    ix=np.full_like(lab,-1,dtype='i4')
    ix[active]=np.arange(n,dtype='i4')
    if not n:
        return None
    first=ix[0][active[0]&lo]
    last=ix[-1][active[-1]&hi]
    r=[];c=[]
    for axis in range(3):
        z=np.moveaxis(ix,axis,0)
        valid=(z[:-1]>=0)&(z[1:]>=0)
        r.append(z[:-1][valid])
        c.append(z[1:][valid])
    row=np.concatenate(r)
    col=np.concatenate(c)
    degree=np.bincount(np.r_[row,col,first,last],minlength=n)
    check(np.all(degree>=1) and np.all(degree<=6),'Invalid coordination')
    idx=np.arange(n,dtype='i4')
    e=-np.ones(len(row),dtype='f8')
    L=sparse.csr_matrix((np.r_[degree,e,e],(np.r_[idx,row,col],np.r_[idx,col,row])),shape=(n,n))
    b=np.zeros(n,dtype='f8')
    b[first]=1.
    start=np.repeat(1.-np.arange(1,len(oil)+1)/(len(oil)+1),active.sum((1,2)))
    return L,b,first,last,start,int((contact==2).sum())


def conductance(oil,lo,hi,method='cg',tol=1.e-9):
    data=graph(oil,lo,hi)
    if data is None:
        return dict(through_nodes=0,through_pieces=0,conductance=0.,effective_pct=0.,imbalance=0.)
    L,b,first,last,start,ncomp=data
    with threadpool_limits(limits=1):
        if method=='cg':
            # Jacobi preconditioning. No constraints at the lateral walls.
            diagonal=L.diagonal()
            M=sparse.linalg.LinearOperator(L.shape,matvec=lambda x:x/diagonal)
            potential,info=cg(L,b,x0=start,M=M,rtol=tol,atol=0.,maxiter=7000)
            check(info==0,'Conjugate gradients failed: '+str(info))
        elif method=='direct':
            potential=spsolve(L,b)
        else:
            raise ValueError(method)
    a=(1.-potential[first]).sum()
    b0=potential[last].sum()
    g=(a+b0)/2
    fl=100*g*(1+len(oil))/lo.size
    balance=abs(a-b0)
    check(np.all(np.isfinite(potential)) and potential.min()>-1.e-4 and potential.max()<1.0001,
          'Not a valid potential')
    check(0.<fl<=100.0001 and balance<1.e-5*max(1,g),'Flux imbalance '+str((a,b0)))
    return dict(through_nodes=len(potential),through_pieces=ncomp,conductance=float(g),effective_pct=float(fl),
                imbalance=float(balance))


def check_graph():
    rng=np.random.default_rng(91)
    for z in (1,3,8,16,32):
        a=np.ones((z,6,9),bool)
        b=np.ones((6,9),bool)
        check(abs(conductance(a,b,b)['effective_pct']-100)<1e-7,'Slab')
        a[:]=False
        a[:,1,2:4]=a[:,4,4]=True
        g=conductance(a,b,b)
        check(abs(g['conductance']-3/(1+z))<1e-7 and g['through_pieces']==2,'Straight columns')
        a[z//2]=False
        check(conductance(a,b,b)['through_nodes']==0,'Barrier')
    for _ in range(36):
        a=rng.random((7,8,9))<rng.uniform(.2,.7)
        b=rng.random((2,8,9))<.7
        g=conductance(a,*b)
        exact=conductance(a,*b,method='direct')
        check(abs(g['conductance']-exact['conductance'])<1.e-6,'Flux check')
    print('15 analytic and 36 direct-solver comparisons passed.',flush=True)
