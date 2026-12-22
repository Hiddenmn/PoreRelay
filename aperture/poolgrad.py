"""Exact unnormalised filter sums on a rooted aperture forest.

The component correlation is the product of (height_parent / height_child)
raised to gamma + 1/2 along the path. No nearest-neighbour truncation is used.
Channels at the same node are independent right-hand sides."""
from __future__ import annotations
import numpy as np
from numba import njit
import torch
from .branch import tree


@njit(cache=True)
def _filter(parent,loglink,power,sums,slope):
    n,k=sums.shape
    u=sums.copy()
    grad=np.zeros_like(u)
    edge=np.exp(power*loglink)
    for j in range(n):
        t=parent[j]
        if t>=0:
            v=edge[j]
            for r in range(k):
                u[t,r]+=v*u[j,r]
                if slope:
                    grad[t,r]+=v*(grad[j,r]+loglink[j]*u[j,r])
    for j in range(n-1,-1,-1):
        t=parent[j]
        if t>=0:
            v=edge[j]
            for r in range(k):
                if slope:
                    grad[j,r]=(1.-v*v)*grad[j,r]+v*(grad[t,r]+loglink[j]*(u[t,r]-2.*v*u[j,r]))
                u[j,r]=(1.-v*v)*u[j,r]+v*u[t,r]
    return u,grad


def edges(t):
    h=t.level.astype('f8')
    return np.log(np.where(t.parent<0,1.,h[t.parent]/h))


@njit(cache=True)
def _input(node,ident,weight,b,nn):
    sums=np.zeros((nn,4),np.float64)
    group=np.full(len(node),-1,np.int8)
    for i in range(len(node)):
        if ident[i]>0 and node[i]>=0:
            k=int(ident[i]<3)+2*int(i>=b)
            group[i]=k
            sums[node[i],k]+=weight[i]
    return sums,group


@njit(cache=True)
def _output(node,sums):
    a=np.zeros((4,len(node)),np.float32)
    for i in range(len(node)):
        j=node[i]
        if j>=0:
            for r in range(4):
                a[r,i]=sums[j,r]
    return a


@njit(cache=True)
def _gather(node,dy,nn):
    g=np.zeros((nn,4),np.float64)
    for i in range(len(node)):
        j=node[i]
        if j>=0:
            for k in range(4):
                g[j,k]+=dy[k,i]
    return g


def scatter(h,ids,w,b,gamma,learn):
    assert h.shape==ids.shape==w.shape and not ids[b:-b].any()
    t=tree(h)
    node=t.node.ravel()
    e=edges(t)
    sums,group=_input(node,ids.ravel(),w.ravel(),b*h.shape[1]*h.shape[2],len(t))
    out,slope=_filter(t.parent,e,.5+gamma,sums,learn)
    y=_output(node,out).reshape((4,*ids.shape))
    return y,(t,e,group,gamma,slope)


def pull(state,dy):
    t,e,group,gamma,slope=state
    grad=_gather(t.node.ravel(),dy.reshape(4,-1),len(t))
    a,_=_filter(t.parent,e,.5+gamma,grad,False)
    out=np.zeros(t.node.size,np.float32)
    pos=group>=0
    out[pos]=a[t.node.ravel()[pos],group[pos]]
    return out.reshape(t.node.shape),np.sum(grad*slope)


class Sums(torch.autograd.Function):
    @staticmethod
    def forward(ctx,height,ids,weight,gamma,band):
        h=height.cpu().numpy()
        m=ids.cpu().numpy()
        w=weight.detach().float().cpu().numpy()
        s=float(gamma.detach().cpu())
        saved=[]
        vals=[]
        for i in range(len(h)):
            p,q=scatter(h[i,0],m[i,0],w[i,0],band,s,any(ctx.needs_input_grad[2:4]))
            vals.append(p)
            saved.append(q)
        ctx.tape=saved
        return torch.as_tensor(np.stack(vals),device=weight.device)

    @staticmethod
    def backward(ctx,dy):
        vals=[pull(q,k) for q,k in zip(ctx.tape,dy.detach().float().cpu().numpy())]
        dw=torch.as_tensor(np.stack([v[0] for v in vals])[:,None],device=dy.device)
        dg=dy.new_tensor(sum(v[1] for v in vals))
        return None,None,dw,dg,None
