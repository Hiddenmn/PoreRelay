"""Two competing geodesics. Exact shortest-arrival values and their pathwise adjoint.

A target t costs sum_i c_i on a six-neighbour dry-pore path starting next to
an observed inner face and ending at t. Oil and water have different sources
and positive voxel costs. A selected shortest path supplies a subgradient
at ties; only distances to the two inner faces are used, never target labels.
"""
import numpy as np
from numba import njit
import torch

@njit(cache=True)
def _up(heap, pos, dist, k, v):
    while k:
        j=(k-1)//2
        u=heap[j]
        if dist[u]<=dist[v]:
            break
        pos[u]=k
        heap[k]=u
        k=j
    pos[v]=k
    heap[k]=v

@njit(cache=True)
def march(c,pore,low,high,phase):
    nz,ny,nx=pore.shape
    plane=ny*nx
    n=nz*plane
    d=np.full(n,np.inf,np.float32)
    parent=np.full(n,-1,np.int32)
    pos=np.full(n,-1,np.int32)
    heap=np.empty(n,np.int32)
    order=np.empty(n,np.int32)
    a=pore.ravel()
    cost=c.ravel()
    m=0
    for face in range(2):
        z0=face*(nz-1)*plane
        q=low.ravel() if face==0 else high.ravel()
        for k in range(plane):
            j=k+z0
            if a[j] and (q[k]>=3 if phase==0 else q[k]==2) and not np.isfinite(d[j]):
                d[j]=cost[j]
                _up(heap,pos,d,m,j)
                m+=1
    t=0
    while m:
        i=heap[0]
        order[t]=i
        t+=1
        m-=1
        if m:
            v=heap[m]
            k=0
            while k*2+1<m:
                j=k*2+1
                if j+1<m and d[heap[j+1]]<d[heap[j]]:
                    j+=1
                u=heap[j]
                if d[u]>=d[v]:
                    break
                pos[u]=k
                heap[k]=u
                k=j
            pos[v]=k
            heap[k]=v
        for j in (i-1,i+1,i-nx,i+nx,i-plane,i+plane):
            if j<0 or j>=n or not a[j]:
                continue
            if abs(i-j)==1 and i//nx!=j//nx:
                continue
            if abs(i-j)==nx and i//plane!=j//plane:
                continue
            # The entry cost of j does not depend on the predecessor.
            # Its first settled neighbour always gives an optimal route.
            if not np.isfinite(d[j]):
                d[j]=d[i]+cost[j]
                parent[j]=i
                _up(heap,pos,d,m,j)
                m+=1
    return d.reshape((nz,ny,nx)),parent,order[:t].copy()

@njit(cache=True)
def adjoint(g,parent,order):
    vals=g.ravel().copy()
    grad=np.zeros_like(vals)
    for k in range(len(order)-1,-1,-1):
        i=order[k]
        grad[i]=vals[i]
        j=parent[i]
        if j>=0:
            vals[j]+=vals[i]
    return grad.reshape(g.shape)

class Arrival(torch.autograd.Function):
    @staticmethod
    def forward(ctx,cost,pore,lo,hi):
        cost=cost.detach().float().contiguous().cpu().numpy()
        a=pore.detach().bool().contiguous().cpu().numpy()
        left=lo.detach().contiguous().cpu().numpy()
        right=hi.detach().contiguous().cpu().numpy()
        assert np.isfinite(cost).all() and cost.min()>0 and cost.shape[1]==2
        y=np.empty_like(cost)
        ctx.route=[]
        ctx.dev=lo.device
        for i in range(len(cost)):
            for phase in range(2):
                dist,parent,order=march(cost[i,phase],a[i,0],left[i],right[i],phase)
                y[i,phase]=dist
                if ctx.needs_input_grad[0]:
                    ctx.route.append((parent,order))
        return torch.from_numpy(y).to(ctx.dev)

    @staticmethod
    def backward(ctx,g):
        dy=g.detach().float().contiguous().cpu().numpy()
        grad=np.empty_like(dy)
        for k,(parent,order) in enumerate(ctx.route):
            i,j=divmod(k,2)
            grad[i,j]=adjoint(dy[i,j],parent,order)
        return torch.from_numpy(grad).to(ctx.dev),None,None,None

def fronts(x,cost):
    return Arrival.apply(cost,x.cut(x.dry)>=.5,x.low[:,0,-1],x.high[:,0,0])

def test():
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse import coo_matrix
    rng=np.random.default_rng(4412)
    for it in range(32):
        shape=(5,6,7)
        n=np.prod(shape)
        a=rng.random(shape)<(it%8)/7
        low,high=rng.integers(0,5,(2,*shape[1:]),dtype='u1')
        c=rng.uniform(.2,3.,shape).astype('f4')
        idx=np.arange(n).reshape(shape)
        phase=it%2
        on=np.zeros(shape,bool)
        on[[0,-1]]=(np.stack([low,high])>=3 if phase==0 else np.stack([low,high])==2)
        j=idx[on&a].tolist()
        i=[n]*len(j)
        for axis in range(3):
            z=idx.swapaxes(0,axis)
            x,y=z[:-1],z[1:]
            ok=a.ravel()[x]&a.ravel()[y]
            i.extend(x[ok]);j.extend(y[ok])
            i.extend(y[ok]);j.extend(x[ok])
        matrix=coo_matrix((c.ravel()[j],(i,j)),shape=(n+1,n+1)).tocsr()
        cost,path=dijkstra(matrix,indices=n,return_predecessors=True)
        d,parent,order=march(c,a,low,high,phase)
        np.testing.assert_allclose(d.ravel(),cost[:-1],rtol=2.e-6)
        g=rng.normal(size=shape).astype('f4')
        grad=adjoint(g,parent,order)
        ref=np.zeros(n)
        for v in np.flatnonzero(np.isfinite(cost[:-1])):
            k=v
            while k!=n:
                ref[k]+=g.ravel()[v]
                k=path[k]
        np.testing.assert_allclose(grad.ravel(),ref,atol=4.e-6)
    print('32 positive-cost volumes: all arrivals and selected-path gradients match independent sparse solver.')

if __name__=='__main__':
    test()
