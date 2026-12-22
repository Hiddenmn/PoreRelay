"""Partition missing pore sites by label support, using only the two bands and dry scan."""
import argparse
from pathlib import Path
import numpy as np
from scipy import ndimage
from run import runner, torch
from aperture import d8crown
from aperture.d8hierarchy import roots
from aperture.d8balance import isolated
from aperture.packets import csv_write
from aperture.cohort import BAND
if __package__:
    from .component_scores import forest
else:
    from component_scores import forest


def support(p):
    x=runner.observations(p,'cpu',True)
    d8crown.prepare(x,None)
    t=forest(x)
    dry=x.dry[0,0].numpy()>=.5
    ids=x.observed()[0,0].numpy()
    observed=(ids>0)&dry
    assert not observed[BAND:-BAND].any()
    assert np.array_equal(t.node>=0,dry)
    root=roots(t.parent)
    direct=np.bincount(t.node[observed],minlength=len(root))>0
    connected=np.bincount(root[t.node[observed]],minlength=len(root))>0
    assert not (direct & ~connected[root]).any()
    # Independent component check at the lowest aperture level.
    comp,n=ndimage.label(dry)
    assert n==(t.parent<0).sum()
    has_obs=np.bincount(comp[observed],minlength=n+1)>0
    assert np.array_equal(has_obs[comp[dry]],connected[root[t.node[dry]]])
    zone=np.s_[BAND:-BAND,16:-16,16:-16]
    j=t.node[zone]
    assert j.shape[1:]==(320,320)
    allowed=(~isolated(dry,ids))[zone] & (j>=0)
    idx=j[allowed]
    a=direct[idx]
    b=connected[root[idx]]
    result=dict(nodes=len(root),nodes_with_labels=int(direct.sum()),
                pore_sites=int((j>=0).sum()),eligible=int(len(idx)),direct=int(a.sum()),
                elsewhere=int((~a&b).sum()),unobserved=int((~b).sum()))
    assert result['direct']+result['elsewhere']+result['unobserved']==result['eligible']
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fields',type=Path,default=Path('registered'))
    parser.add_argument('--output',type=Path,default=Path('support.csv'))
    args=parser.parse_args()
    torch.set_num_threads(2)
    rows=[]
    for split,g,n in [('test',32,6),('test',16,6),('pak',32,12),('diagonal',32,48)]:
        d=args.fields/split
        if split=='test':d=d/f'g{g}'
        files=sorted((d/'inputs').glob('*/bands.npz'))
        assert len(files)==n
        for f in files:
            key=f.parent.name
            target=key.split('_')[0] if split=='test' else 'Pak'
            r=dict(split=split,target=target,gap=g,key=key,**support(f))
            rows.append(r)
            print(split,key,g,r['eligible'],r['direct'],r['elsewhere'],r['unobserved'],flush=True)
    assert len(rows)==72
    args.output.parent.mkdir(exist_ok=True,parents=True)
    csv_write(args.output,rows)


if __name__=='__main__':main()
