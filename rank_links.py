"""Rank links in one reconstructed gap or recompute the pooled ranks from the study."""
import argparse
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from aperture.link_scores import sweep, summary, curve
from aperture.measure import connections, patches


def predict(bands, prediction, out, pak):
    with np.load(bands,allow_pickle=False) as f, np.load(prediction,allow_pickle=False) as scores:
        step = 2 if pak else 1
        lo = f['low'][-1,16:336:step,16:336:step] >= 3
        hi = f['high'][0,16:336:step,16:336:step] >= 3
        oil = scores['oil']
    a,b = patches(lo), patches(hi)
    level = sweep(lo,hi,a,b,oil)
    assert np.array_equal(level>=.5,connections(lo,oil>=.5,hi,a,b))
    rows = []
    for i,j in np.ndindex(level.shape):
        ya,xa = divmod(int(a[i]),lo.shape[1])
        yb,xb = divmod(int(b[j]),hi.shape[1])
        rows.append([i,j,ya,xa,yb,xb,float(level[i,j])])
    with out.open('x',newline='',encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(['lower_index','upper_index','lower_row','lower_col','upper_row','upper_col','score'])
        w.writerows(sorted(rows,key=lambda q:-q[-1]))
    print(len(rows),'possible links;',int((level>=.5).sum()),'at threshold 0.5.')


def key(r):
    return r['arm'],r['source'],int(r['seed'])


def read(base,name):
    with (base/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def two_stages(ids, stored, actual, addresses):
    """Compare the same terminal pairs in the same fits, including missed pairs."""
    index = {key:i for i,key in enumerate(ids)}
    core = 'redis.trend_lift'
    ordered = sorted((src,seed) for arm,src,seed in ids if arm == core)
    start, end = [stored[[index[a,src,seed] for src,seed in ordered]]
                  for a in (core,core+'~front')]
    for truth, name in [(actual,'missed links'), (~actual,'rejected non-links')]:
        pick = truth[None,:] & (start < .5) & (end < .5)
        if pick.any():
            print(name, 'at both stages:', int(pick.sum()), 'median scores',
                  *(float(np.median(u[pick].astype('f8'))) for u in (start,end)))
    for j in np.flatnonzero(~actual & ((start >= .5) & (end >= .5)).all(axis=0)):
        print('Persistent false link:',addresses[j],
              'ranges',[(float(a[:,j].min()),float(a[:,j].max())) for a in (start,end)])
    # At either extreme all ties are broken, one item at a time.
    k = np.arange(1, 1 + int(actual.sum()))
    for stage, data in [('paths',start),('refinement',end)]:
        values = []
        for s in data:
            pos, neg = np.sort(s[actual])[::-1], np.sort(s[~actual])
            values.append([np.mean(k/(k + len(neg) - np.searchsorted(neg,pos,side=side)))
                           for side in ('left','right')])
        print(stage,'AP with true links last or first in every tie (%):',
              100*np.mean(values,axis=0))


def recalculate(base,split):
    group = {key(r):r for r in read(base,split+'_links')}
    ranks = {key(r):r for r in read(base,split+'_precision')}
    assert set(group)==set(ranks)
    scores=defaultdict(list)
    with np.load(base/'endpoints'/(split+'.npz'),allow_pickle=False) as f:
        actual,stored,shared = f['actual'],f['score'],f['shared']
        addresses = list(zip(f['key'],f['lower_index'],f['upper_index']))
        assert len(addresses)==len(set(addresses))==len(actual)
        assert stored.shape==shared.shape==(len(group),len(actual))
        assert (shared<=stored).all() and not shared[:,~actual].any()
        ids=list(zip(f['arm'],f['source'],f['seed']))
        assert len(set(ids))==len(ids)==len(group)
        for k,g in enumerate(ids):
            vals = summary([dict(actual=actual,score=stored[k],shared=shared[k])])
            row = group[g]
            for name in ('n','positive','linked','shared','spurious'):
                assert vals[name]==int(row[name])
            assert abs(vals['ap']-float(row['ap']))<1.e-7
            _,pr,rc=curve(actual,stored[k])
            n=int(actual.sum())
            t=pr[np.searchsorted(np.rint(rc*n).astype('i8'),np.arange(1,n+1))]
            expected=[float(ranks[g]['p'+str(j+1)]) for j in range(n)]
            np.testing.assert_allclose(t,expected,rtol=0.,atol=1.e-9)
            scores[g[0]].append(vals['ap'])
        t=np.where(actual)[0]
        for row in read(base,split+'_true_pairs'):
            j=t[int(row['pair'])-1]
            assert addresses[j]==(row['key'],int(row['lower_index']),int(row['upper_index']))
            a=f['arm']==row['arm']
            assert a.sum()==int(row['fits'])
            assert (stored[a,j]>=.5).sum()==int(row['recovered'])
            assert (shared[a,j]>=.5).sum()==int(row['common'])
        print(split,int(actual.sum()),'links in',len(actual),'candidates')
        two_stages(ids,stored,actual,addresses)
        if split=='test':
            for rock in ('BC','WF'):
                keep=np.char.startswith(f['key'],rock)
                for a in ('redis.trend_lift','redis.trend_lift~front'):
                    vals=[]
                    for pred in stored[f['arm']==a]:
                        _,p,r=curve(actual[keep],pred[keep])
                        vals.append(100*np.dot(p,np.diff(np.r_[0.,r])))
                    print(rock,a,len(vals),'runs, %.4f%% link AP'%np.mean(vals))
    for method,vals in scores.items():
        print(method,'%.4f%% mean link AP'%np.mean(vals))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path)
    p.add_argument('--bands',type=Path)
    p.add_argument('--prediction',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--pak',action='store_true')
    args=p.parse_args()
    if args.archive:
        for s in ('test','pak'):
            recalculate(args.archive,s)
    elif all([args.bands,args.prediction,args.output]):
        predict(args.bands,args.prediction,args.output,args.pak)
    else:
        p.error('Supply --archive or all of --bands, --prediction and --output.')


if __name__=='__main__':
    main()
