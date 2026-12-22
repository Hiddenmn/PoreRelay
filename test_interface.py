"""Independent enumeration of the observed neighbourhoods and synchronous update."""
from run import np,torch
from aperture.d8data import Sample
from aperture.interface import Interface
from scipy.special import expit

def brute(S,D,Y,L,A,points,dim):
    for z,j,k in points:
        center=(z,j,k)
        U=V=W=0.
        for h in (range(-2,3) if dim==3 else [0]):
            for a in range(-2,3):
                for b in range(-2,3):
                    t=(z+h,j+a,k+b)
                    if any(v<0 or v>=s for v,s in zip(t,S.shape)):continue
                    r=max(abs(h),abs(a),abs(b))
                    if r==1:U+=float(Y[t])
                    if r==2:V+=float(Y[t])
                    if r<=1:W+=float(S[t])
        u,v=U/(3**dim-1),V/(5**dim-3**dim)
        g=[float(S[center]),float(D[center])/max(1.,float(L[center])),float(D[center])/5.,W/3**dim]
        yield [1,*g,u,v,u*u,v*v,*(u*t for t in g)],float(A[center])

@torch.inference_mode()
def verify(device='cpu'):
    torch.set_num_threads(1)
    rng=np.random.default_rng(70293)
    S=(rng.random((24,7,8))>.41).astype('f4')
    D=S*rng.uniform(.1,4.,S.shape).astype('f4')
    L=D+rng.uniform(.1,4.,S.shape).astype('f4')
    closed=rng.random(S.shape)<.05
    closed[:,0,0]=True
    S[:,0:3,-3:]=0.
    P=rng.random(S[8:-8].shape).astype('f4')
    K=np.where(S>.5,2+(rng.random(S.shape)<.3),1)
    def tensor(x):return torch.from_numpy(np.ascontiguousarray(x))[None,None].to(device)
    from scipy.ndimage import maximum_filter
    keep=(~closed)&(maximum_filter(S,3)>.5)
    for count in [8,4,1]:
        dim=3 if count==8 else 2
        labels=np.zeros_like(K)
        labels[8-count:8]=K[8-count:8]
        labels[-8:-8+count if count<8 else None]=K[-8:-8+count if count<8 else None]
        other=torch.cat([tensor(D),tensor(L)],dim=1)
        x=Sample(tensor(labels[:8]),tensor(labels[-8:]),8,tensor(S),other)
        solver=Interface(x,tensor(closed))
        assert solver.dim==dim
        observed=labels>=3
        idx=(labels>0)&keep
        if dim==3:idx[:2]=False;idx[6:18]=False;idx[-2:]=False
        X,y=zip(*brute(S,D,observed,L,observed,np.argwhere(idx),dim))
        X,y=np.array(X),np.array(y)
        w=np.zeros(13)
        for _ in range(7):
            p=expit(X@w)
            V=np.diag(np.maximum(.005,p*(1.-p)))
            w+=np.linalg.solve(X.T@V@X+np.eye(13),X.T@(y-p)-w)
        np.testing.assert_allclose(solver.beta.cpu().numpy(),w,atol=1.6e-5,rtol=1.e-5)
        q=observed.astype('f4')
        q[8:-8]=P
        it=solver.trace(tensor(P),3)
        np.testing.assert_array_equal(next(it).cpu().numpy()[0,0],P)
        points=np.argwhere(keep[8:-8])+(8,0,0)
        for j in range(3):
            Z,_=zip(*brute(S,D,q,L,observed,points,dim))
            q[tuple(points.T)]=expit(np.array(Z)@w)
            actual=next(it).cpu().numpy()[0,0].copy()
            np.testing.assert_allclose(actual,q[8:-8],atol=2.e-5)
            np.testing.assert_array_equal(actual[~keep[8:-8]],P[~keep[8:-8]])
            np.testing.assert_array_equal(x.observed().cpu()[0,0].numpy(),labels)
        # Initial centre probability drops out of its own first update.
        changed=P.copy()
        center=tuple(points[len(points)//2]-(8,0,0))
        changed[center]=1.-changed[center]
        original=solver.apply(tensor(P),1)
        alternate=solver.apply(tensor(changed),1)
        assert abs(float((original-alternate)[0,0][center]))<2.e-6
        # Altering a slice cannot propagate over more than two planes per step.
        changed=P.copy();changed[0]=1-changed[0]
        alternate=solver.apply(tensor(changed),2)
        original=solver.apply(tensor(P),2)
        np.testing.assert_allclose(alternate[0,0,5:].cpu().numpy(),original[0,0,5:].cpu().numpy(),atol=2.e-6)
        muted=Interface(x,tensor(np.ones_like(closed)))
        np.testing.assert_array_equal(muted.apply(tensor(P),3).cpu().numpy()[0,0],P)
    print(device,'Observed-only ridge fit and 3 field updates agree with explicit neighbourhood enumeration.')
if __name__=='__main__':
    import sys
    verify(sys.argv[1] if len(sys.argv)>1 else 'cpu')
