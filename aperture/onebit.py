"""A binary measurement and the value of choosing between two equal-prior sites.

Check the mixed-derivative integral against the literal success probabilities
of both decision rules. Unit tests require no rock volumes or fitted models.
"""
from functools import lru_cache
import numpy as np
from scipy.special import roots_hermitenorm, expit, roots_legendre


@lru_cache(None)
def normal(n):
    x,w = roots_hermitenorm(n)
    return x[:,None], x[None,:], np.outer(w,w)/(2*np.pi)


def rule(mu,nu,v,w,c,n=160):
    """E[f(U)g(V)] and E[f(U)(1-g(V))]; split into sum and difference."""
    x,y,q = normal(n)
    r = c/np.sqrt(v*w)
    a,b = np.sqrt((1+r)/2), np.sqrt((1-r)/2)
    f = expit(mu + np.sqrt(v)*(a*x+b*y))
    g = expit(nu + np.sqrt(w)*(a*x-b*y))
    return np.array([np.sum(q*f*g),np.sum(q*f*(1-g))])


def integral(mu,nu,v,w,c1,c0,n=128,m=24):
    """Different coordinates for the derivative identity: condition V on U."""
    x,y,q = normal(n)
    f = expit(mu + np.sqrt(v)*x)
    jac = q*(f*(1-f))
    z,weights = roots_legendre(m)
    total = 0.
    for t,wt in zip((c1+c0+(c1-c0)*z)/2,weights):
        g = expit(nu + (t/np.sqrt(v))*x + np.sqrt(w-t*t/v)*y)
        total += wt*np.sum(jac*g*(1-g))
    return float((c1-c0)*total/2)


def check(mu,nu,v,w,c1,c0):
    assert v>0 and w>0 and c1*c1<v*w and c0*c0<v*w
    a = rule(mu,nu,v,w,c1)
    b = rule(mu,nu,v,w,c0)
    p = (a.sum()+b.sum())/2
    success = a[0]+b[1]
    oracle = np.maximum(a,b).sum()
    theory = integral(mu,nu,v,w,c1,c0)
    change = max(abs(success-p-theory),abs(oracle-p-abs(theory)),
                 abs(a.sum()-b.sum()),abs(a[0]-b[0]-theory),
                 abs(b[1]-a[1]-theory))
    assert (c1==c0 and theory==0) or (c1-c0)*theory>0
    assert abs(theory)<=abs(c1-c0)/16
    assert change<1e-11, (mu,nu,v,w,c1,c0,change)
    return float(change), float(p), float(oracle), theory


def two_site_example():
    """Unconditional placement and conditional choice in the A, B, R example."""
    v, r = 1.75, (3/7)**5
    c = v*np.exp(-16/100)
    gap,p,correct,gain = check(0.,0.,v,v,c,c*r)
    opposite = 2*rule(0.,0.,v,v,v*r)[1]
    # A second check by enumerating the 3 labels under Gaussian quadrature.
    # B and R share a branch, z_B=z_A is 16 steps from the observed face.
    x,y,weights = normal(84)
    from_b = expit(np.sqrt(v)*x)
    for_a = expit(np.sqrt(v)*(r*x+np.sqrt(1-r*r)*y))
    different = win = 0.
    for t,weight in zip(*roots_hermitenorm(84)):
        observed = expit((c*x+np.sqrt(v*v-c*c)*t)/np.sqrt(v))
        b_only = from_b*(1-for_a)
        a_only = for_a*(1-from_b)
        win += weight*np.sum(weights*(observed*b_only+(1-observed)*a_only))
        different += weight*np.sum(weights*(b_only+a_only))
    error = max(abs(different/np.sqrt(2*np.pi)-opposite),
                abs(win/different-(.5+gain/opposite)), gap)
    assert error<1e-11
    print('Example: P(opposite)',opposite,'P(select oil)',correct,
          'P(select oil | opposite)',win/different,'error',error)
    return error


def verify():
    count,err = 0,0.
    for mu,nu in ((0.,0.),(-2.,1.5),(.7,-.4),(3.6,2.1)):
        for v,w in ((.3,.6),(1.75,1.75),(.25,3.),(3.5,2.),(1.,4.)):
            for r1,r0 in ((0,0),(.4,.4),(.6,0),(0,.6),(.02,.97),(.97,.02)):
                e,*_ = check(mu,nu,v,w,r1*np.sqrt(v*w),r0*np.sqrt(v*w))
                err = max(err,e)
                count += 1
    print('One observed bit:',count,'tests; maximum discrepancy',err)
    return max(err,two_site_example())


if __name__=='__main__':
    verify()
