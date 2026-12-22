"""CPU-only algebra, differentiation and transport checks; no study files required."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from . import branch,retained,throat,sameheight,supportlaw,transport,visibility,risk
from .panelstats import signs,holm


def validate():
    from scipy.stats import binomtest
    for m in range(13):
        for wins in range(m+1):
            x=[1.]*wins+[-1.]*(m-wins)+[0.]*(12-m)
            p=signs(x)
            ref=binomtest(wins,m,.5).pvalue if m else 1.
            assert p['p']==ref
    assert np.allclose(holm([.02,.009,.03,.03]),[.06,.036,.06,.06])
    print('Exact tests verified')
    branch.exercise()
    retained.exercise()
    throat.verify()
    sameheight.verify()
    supportlaw.verify()
    visibility.verify()
    visibility.quadrature()
    risk.verify()
    from . import onebit
    onebit.verify()
    from . import twins
    twins.check()
    from . import witness
    witness.check()
    from .learning import paths
    print('Fixed forward and changed backward:',paths())
    from . import aliasing,capacity
    aliasing.check()
    capacity.brute()
    from . import nearer
    nearer.verify()
    from . import fluids
    fluids.verify()
    transport.check_graph()
    from .inspect_volume import verify as check_exports
    check_exports()


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=1,user_api='blas'):
        validate()
