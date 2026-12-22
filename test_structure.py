"""Run the CPU checks with 'python test_structure.py' in the code directory."""
from run import np, torch
from aperture import conserve, arrival
from aperture.branch import tree
from scipy.special import expit
from scipy.ndimage import label

def bottlenecks(level):
    """All pairs, independent max-min recursion on the six-neighbour grid."""
    ix=np.arange(level.size).reshape(level.shape)
    h=level.ravel()
    x=np.diag(h)
    for axis in range(3):
        a=ix.swapaxes(0,axis)
        i,j=a[:-1],a[1:]
        x[j,i]=x[i,j]=np.minimum(h[i],h[j])
    for i in range(len(h)):
        np.maximum(x,np.minimum(x[:,[i]],x[[i],:]),out=x)
    return x

def loss(y,z):
    return np.sum(np.logaddexp(0.,z)-z*y)

def test_invariants():
    nchecks=0
    rng=np.random.default_rng(5607)
    for it in range(32):
        h=rng.integers(0,2+it%6,(3,4,5)).astype('i4')
        T=tree(h)
        i=T.node.ravel().astype('i8')
        keep=rng.random(len(i))>=.19
        i[~keep]=-1
        off,ind=conserve.group_csr(i)
        z=rng.normal(0.,1.9,len(i))
        y=(rng.random(len(i))<.27).astype('f8')
        d=rng.normal(0.,2.,len(i))
        d[i<0]=0.
        b,err=conserve.tilt(z,d,off,ind)
        assert err<2.e-10
        p=expit(z)
        q=expit(b)
        np.testing.assert_allclose(p[i<0],q[i<0],atol=1.e-13)
        # Preserve the count for every anchor site and every threshold.
        cross=bottlenecks(h)
        for k in range(1,h.max()+1):
            Q=(cross>=k).astype('f8')
            np.testing.assert_allclose(Q@p,Q@q,atol=2.e-10)
            nchecks+=len(Q)
            # The largest accessible count error selects all positive
            # components, or all negative ones. Test by enumeration.
            marks,n=label(h>=k)
            if n<=12:
                code=np.arange(2**n,dtype='i8')[:,None]
                first=[np.flatnonzero(marks.ravel()==j)[0] for j in range(1,n+1)]
                selection=((code>>np.arange(n))&1)
                accessible=selection@Q[first,:]
                assert accessible.max()<=1.
                a=np.bincount(marks.ravel(),weights=p-y)[1:]
                worst=.5*(abs(a.sum())+abs(a).sum())
                np.testing.assert_allclose(abs(accessible@(p-y)).max(),worst,atol=1.e-10)
        # Verify the loss identity and the within-stratum log odds.
        shifts=b-z-d
        penalty=0.
        offsets=rng.normal(0,3,len(off))
        delta=d.copy()
        for node in range(len(off)-1):
            loc=ind[off[node]:off[node+1]]
            if not len(loc):continue
            np.testing.assert_allclose(shifts[loc],shifts[loc[0]],atol=1.e-10)
            penalty+=shifts[loc[0]]*np.sum(y[loc]-p[loc])
            delta[loc]+=offsets[node]
        raw=z+d
        improves=loss(y,raw)-loss(y,b)
        kl=loss(q,raw)-loss(q,b)
        np.testing.assert_allclose(improves,kl+penalty,atol=2.e-9)
        assert kl>=-1.e-10
        np.testing.assert_allclose(conserve.tilt(z,delta,off,ind)[0],b,atol=1.e-9)
    print(nchecks,'bottleneck queries; conditional odds, local projection and log-loss identity OK.')

if __name__=='__main__':
    torch.set_num_threads(1)
    arrival.test()
    conserve.check()
    test_invariants()
