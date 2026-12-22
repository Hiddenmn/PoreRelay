"""Input geometry, fixed pore-graph comparator and attainable support by depth."""
from run import *
from aperture.d8balance import isolated_tensor
from aperture.arrival import fronts
from aperture.cohort import ZONE
from aperture.panelmetrics import jaccard
from scipy.ndimage import distance_transform_cdt

@torch.inference_mode()
def nearest(x):
    # Geodesic Voronoi rule on the visible pore graph with six unit edges.
    mask=x.cut(x.dry)>=.5
    cost=torch.ones_like(mask,dtype=torch.float32).expand(-1,2,-1,-1,-1)
    a,b=fronts(x,cost)[0].numpy()
    io,iw=np.isfinite(a),np.isfinite(b)
    ties=(a==b)&io
    cmp=io&(a<=b)
    score=np.zeros_like(a)
    score[io&~iw]=1.
    k=io&iw
    score[k]=(b[k]+.5)/(a[k]+b[k]+1.)
    assert np.array_equal(score>=.5,cmp)
    return score,dict(two=k,only_oil=io&~iw,only_water=iw&~io,
                neither=mask[0,0].numpy()&~io&~iw,tie=ties)

def check():
    from aperture.d8data import Sample
    # In an unobstructed box the minimum equals the integer city-block distance to either face.
    for f in range(10):
        rng=np.random.default_rng(300+f)
        lo,hi=[rng.integers(2,4,(8,12,13)) for _ in range(2)]
        x=Sample(*[torch.as_tensor(u)[None,None] for u in (lo,hi)],16,torch.ones(1,1,32,12,13))
        z,parts=nearest(x)
        obs=np.concatenate((lo[-1:],np.zeros((16,12,13)),hi[:1]))
        i,j=[distance_transform_cdt(obs!=label,metric='taxicab')[1:-1] for label in [3,2]]
        np.testing.assert_allclose(z,(j+.5)/(i+j+1),rtol=1.e-7)
        assert parts['two'].all()
    print('Pore graph agrees with both analytical distances on ten open boxes.')

if __name__=='__main__':
    check()
