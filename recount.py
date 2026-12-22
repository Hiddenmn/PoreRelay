"""Rebuild primary IoU, paired comparisons and transfer scores from per-volume counts.

This path uses CSV files and scipy only. It does not import the experiment code.
"""
from pathlib import Path
import argparse,csv,json,itertools,math,statistics
from collections import defaultdict
from scipy.stats import t

def index(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

def score(r):
    hit,actual,pos,union=(int(r[k]) for k in ('hit','true','positive','union'))
    assert 0<=hit<=min(actual,pos) and union==actual+pos-hit and union>0
    assert int(r['missed'])+int(r['linked'])==int(r['real'])
    assert int(r['shared'])<=int(r['linked'])
    v=100*hit/union
    assert math.isclose(v,float(r['oil']),abs_tol=1.e-7)
    return v

def paired(a,b):
    effect=[x-y for x,y in zip(a,b,strict=True)]
    n=len(effect)
    mean=statistics.mean(effect)
    width=t.ppf(.975,n-1)*statistics.stdev(effect)/math.sqrt(n)
    extreme=0
    for signed in itertools.product(*[(x,-x) for x in effect]):
        extreme+=abs(math.fsum(signed))>=abs(math.fsum(effect))-1e-10
    return [mean,mean-width,mean+width,extreme/2**n]

def comparisons(expected,tests,arms,choice):
    assert len(tests)==len(expected) and set(tests)=={r['control'] for r in expected}
    rank=sorted(tests,key=lambda k:tests[k][3])
    last=0.
    print('PoreRelay minus comparison, in IoU points; paired 95% intervals; adjusted two-sided p')
    for i,k in enumerate(rank):
        m,lo,hi,p=tests[k]
        last=max(last,min(1.,p*(len(rank)-i)))
        r,=[r for r in expected if r['control']==k]
        assert r['model']==choice
        for key,v in zip(('mean','lo','hi','p','holm'),(m,lo,hi,p,last),strict=True):
            assert abs(float(r[key])-v)<1.e-7
        print(f"{arms[k]['name']:33}  {m:+5.2f} [{lo:+5.2f},{hi:+5.2f}]  {last:.5f}")

def baseline_pairs(folder,choice,seeds):
    """Equal-rock differences for two readouts, paired by training seed."""
    rows=index(folder/'fits.csv')
    fits={(r['arm'],int(r['gap']),int(r['seed'])):r for r in rows}
    assert len(fits)==len(rows) and len(set(seeds))==len(seeds)==12
    for g in (32,16):
        for k in ('arch.dynds','tubular.dynds','kernel.local','pool.p2r10_one'):
            cells=[]
            for metric in ('oil','quota'):
                def series(arm):
                    return [float(fits[arm,g,int(s)][metric]) for s in seeds]
                control=series(k)
                diff=[x-y for x,y in zip(series(choice),control,strict=True)]
                d=statistics.mean(diff)
                hw=t.ppf(.975,len(diff)-1)*statistics.stdev(diff)/math.sqrt(len(diff))
                cells.append((statistics.mean(control),d,d-hw,d+hw))
            yield g,k,cells

def primary(folder,arms,choice,seeds):
    strata=defaultdict(dict)
    obs=index(folder/'primary.csv')
    for r in obs:
        k=r['arm'],int(r['gap']),int(r['seed']),r['target']
        assert r['key'] not in strata[k]
        strata[k][r['key']]=score(r)
    allmeans={}
    for name in arms:
        for h in (16,32):
            series=[]
            for j in [0] if name in ('clip','nearest') else seeds:
                bc,wf=(strata[name,h,j,target] for target in ('BC','WF'))
                assert len(bc)==2 and len(wf)==4
                series.append((statistics.mean(bc.values())+statistics.mean(wf.values()))/2)
            allmeans[name,h]=series
    listed=index(folder/'summary.csv')
    assert len(listed)==len(allmeans) and len(obs)==6*sum(map(len,allmeans.values()))
    for r in listed:
        m=statistics.mean(allmeans[r['arm'],int(r['gap'])])
        assert abs(m-float(r['oil']))<1.e-7
    print('Primary:',len(obs),'reconstructions')
    for name in ('crown.p2r10_full','arch.dynds','kernel.local',choice):
        print(f"{name:32} 32: {statistics.mean(allmeans[name,32]):.2f}   16: {statistics.mean(allmeans[name,16]):.2f}")
    expected=index(folder/'contrasts.csv')
    tests={k:paired(allmeans[choice,32],allmeans[k,32]) for k in arms if int(arms[k]['primary_contrast'])}
    comparisons(expected,tests,arms,choice)
    print('Baseline differences [95% CI], threshold and matched count')
    for g,k,cells in baseline_pairs(folder,choice,seeds):
        assert math.isclose(statistics.mean(allmeans[k,g]),cells[0][0],abs_tol=1.e-7)
        assert math.isclose(statistics.mean(allmeans[choice,g]),sum(cells[0][:2]),abs_tol=1.e-7)
        print(g,arms[k]['name'],*[f'{d:+.2f} [{l:.2f}, {h:.2f}]' for _,d,l,h in cells])

def local_changes(folder):
    """Recalculate the local update's IoU change from gained/lost counts."""
    counts=defaultdict(dict)
    regions=('interior','wall','rim','far')
    for r in index(folder/'iteration_counts.csv'):
        if r['step']!=r['gap']:continue
        key=r['gap'],r['key'],r['seed']
        assert r['region'] not in counts[key]
        counts[key][r['region']]=r
    checks=index(folder/'region_changes.csv')
    assert len(counts)==len(checks)==144
    values=defaultdict(list)
    for row in checks:
        gap,key,seed=row['gap'],row['key'],row['seed']
        part=counts.pop((gap,key,seed))
        whole=part['all']
        assert whole['target']==row['target'] and len(part)==5
        h,u=int(whole['hit']),int(whole['union'])
        changes={k:(int(v['restored'])-int(v['lost']),int(v['added'])-int(v['corrected']))
                 for k,v in part.items()}
        assert tuple(map(sum,zip(*(changes[r] for r in regions))))==changes['all']
        old=(h-changes['all'][0])/(u-changes['all'][1])
        for k,(a,b) in changes.items():
            gain=100*(a-old*b)/u
            assert abs(float(row[k])-gain)<1.e-9
            values[gap,k,row['target']].append(gain)
        assert abs(float(row['all'])-100*(h/u-old))<1.e-9
    assert not counts
    for g in ('32','16'):
        print(g,'planes, contribution to change in IoU points')
        for r in (*regions,'all'):
            pair=[values[g,r,m] for m in ('BC','WF')]
            assert list(map(len,pair))==[24,48]
            print(f'  {r:12s} {statistics.mean(map(statistics.mean,pair)):+.3f}')

def transfer(folder,arms,seeds,prefix,choice):
    obs=index(folder/(prefix+'_cases.csv'))
    benchmark=index(folder/(prefix+'_summary.csv'))
    iscentre=prefix=='pak'
    cols='central_transfer' if iscentre else 'peripheral_transfer'
    expected={k for k in arms if int(arms[k][cols])}
    assert expected=={r['arm'] for r in obs}
    byfit=defaultdict(dict)
    for r in obs:
        k=r['arm'],r['source'],int(r['seed'])
        assert r['key'] not in byfit[k]
        byfit[k][r['key']]=r
    print(prefix,len(obs),'reconstructions')
    assert len(obs)==len(expected)*2*len(seeds)*(12 if iscentre else 48)
    series={}
    for name in arms:
        if name not in expected:continue
        values=[]
        for source,seed in itertools.product(('BC','WF'),seeds):
            items=byfit[name,source,seed].values()
            assert len(items)==(12 if iscentre else 48)
            depth=defaultdict(list)
            for r in items:depth[int(r['start'])].append(score(r))
            assert len(depth)==12 and all(len(v)==(1 if iscentre else 4) for v in depth.values())
            mean=statistics.mean(statistics.mean(v) for v in depth.values())
            values.append([mean]+[sum(int(t[k]) for t in items) for k in ('linked','spurious','shared')])
        series[name]=[statistics.mean((left[0],right[0])) for left,right in zip(values[:len(seeds)],values[len(seeds):],strict=True)]
        means=list(map(statistics.mean,zip(*values,strict=True)))
        rr,=[q for q in benchmark if q['source']=='both' and q['arm']==name]
        for x,k in zip(means,('oil','linked','spurious','shared'),strict=True):assert abs(x-float(rr[k]))<1.e-7
        source_iou=[]
        for src,t in zip(('BC','WF'),(values[:len(seeds)],values[len(seeds):]),strict=True):
            estimate=statistics.mean(x[0] for x in t)
            reference,=[q for q in benchmark if q['source']==src and q['arm']==name]
            assert abs(estimate-float(reference['oil']))<1.e-7
            source_iou.append(estimate)
        print(f"{arms[name]['name']:33} IoU {means[0]:.2f} (BC {source_iou[0]:.2f}/WF1 {source_iou[1]:.2f})   correct/false/common {means[1]:.2f}/{means[2]:.2f}/{means[3]:.2f}")

    if not iscentre:
        limited={k:paired(series[choice],series[k]) for k in series if int(arms[k]['spatial_contrast'])}
        comparisons(index(folder/'diagonal_comparisons.csv'),limited,arms,choice)

def initialisations(folder,arms,choice,seeds):
    records=index(folder/'initialisations.csv')
    means=index(folder/'initialisations_mean.csv')
    assert len(records)==720 and len(means)==10
    base=choice.split('~')[0]
    expected={(r['arm'],r['key'],r['seed'],r['gap']):r for r in index(folder/'primary.csv')}
    keys=set()
    coefficients={}
    by=defaultdict(list)
    for r in records:
        a,k,j,g=(r[h] for h in ('arm','key','seed','gap'))
        assert (a,k,j,g) not in keys and int(j) in seeds
        keys.add((a,k,j,g))
        beta=tuple(float(r['b'+str(i)]) for i in range(13))
        assert coefficients.setdefault((k,g),beta)==beta
        assert r['source']!=r['target'] and k.startswith(r['target']+'_')
        for stage in ('raw','start','final'):
            hit,pos,union=(int(r[stage+'_'+h]) for h in ('hit','positive','union'))
            assert hit<=min(pos,int(r['true'])) and union==pos+int(r['true'])-hit
            value=100.*hit/union
            assert abs(value-float(r[stage+'_iou']))<1.e-7
            if stage=='raw' or a==base:
                origin=choice if stage=='final' else a
                baseline=expected[origin,k,j,g]
                assert abs(value-score(baseline))<1.e-7
            by[g,a,stage,r['target']].append(value)
    assert len(coefficients)==12 and len({(r['arm'],r['gap']) for r in means})==10
    print('Same fitted interface, alternative inputs: original / enclosed rule / iterated IoU')
    for rec in means:
        a,g=rec['arm'],rec['gap']
        values=[]
        for stage in ('raw','start','final'):
            v=[]
            for target,n in [('BC',24),('WF',48)]:
                local=by[g,a,stage,target]
                assert len(local)==n
                v.append(statistics.mean(local))
                assert abs(v[-1]-float(rec[target+'_'+stage]))<1.e-7
            values.append(statistics.mean(v))
            assert abs(values[-1]-float(rec[stage]))<1.e-7
        assert abs(values[-1]-values[0]-float(rec['gain']))<1.e-7
        print(g,arms[a]['name'],*(round(v,3) for v in values))

def switches(folder,arms,choice,seeds):
    records=index(folder/'switches.csv')
    means=index(folder/'switches_mean.csv')
    assert len(records)==5760 and len(means)==5
    reference={(r['arm'],r['source'],r['seed'],r['key']):r for r in index(folder/'diagonal_cases.csv')}
    assert len(reference)==12672
    expected={r['arm'] for r in index(folder/'initialisations.csv')}
    assert len(expected)==5 and {r['arm'] for r in means}==expected
    unique=set()
    fits={}
    windows={i[3] for i in reference}
    assert len(windows)==48
    for r in records:
        a,s,j,k=(r[h] for h in ('arm','source','seed','key'))
        assert a in expected and k in windows and int(j) in seeds and s in ('BC','WF')
        assert (a,s,j,k) not in unique
        unique.add((a,s,j,k))
        beta=tuple(float(r['b'+str(t)]) for t in range(13))
        assert fits.setdefault(k,beta)==beta
        for stage in ('raw','start','final'):
            hit,pos,union,link,fp=(int(r[stage+'_'+h]) for h in ('hit','positive','union','linked','spurious'))
            assert 0<=hit<=min(pos,int(r['true'])) and union==pos+int(r['true'])-hit
            assert 0<=link<=int(r['real']) and 0<=fp<=int(r['pairs'])-int(r['real'])
            assert abs(100.*hit/union-float(r[stage+'_iou']))<1.e-7
            ref=choice if a==choice.partition('~')[0] and stage=='final' else a if stage=='raw' else ''
            if (ref,s,j,k) in reference:
                baseline=reference[ref,s,j,k]
                assert all(int(baseline[c])==v for c,v in zip(('hit','positive','union','linked','spurious'),
                                                                (hit,pos,union,link,fp),strict=True))
    print('Same fitted interface on unseen dolomite locations, 48 fields per fit')
    complete={k for (_,_,_,k),r in reference.items() if int(r['missing'])==0}
    assert len(complete)==41
    finals={}
    for row in means:
        g=[r for r in records if r['arm']==row['arm']]
        total=len(seeds)*2
        assert len(g)==48*total
        by_fit=defaultdict(list)
        for rec in g:
            by_fit[rec['source'],rec['seed']].append(rec)
        assert len(by_fit)==total and all(len(z)==48 for z in by_fit.values())
        def pooled(rows,tag):
            return 100.*sum(int(r[tag+'_hit']) for r in rows)/sum(int(r[tag+'_union']) for r in rows)
        def pooled_mean(tag):
            return statistics.mean(pooled(rows,tag) for rows in by_fit.values())
        def complete_mean(tag):
            return statistics.mean(float(r[tag+'_iou']) for r in g if r['key'] in complete)
        for stage in ('raw','start','final'):
            x=statistics.mean(float(r[stage+'_iou']) for r in g)
            recall=100.*sum(int(r[stage+'_linked']) for r in g)/sum(int(r['real']) for r in g)
            fp=sum(int(r[stage+'_spurious']) for r in g)/total
            for suffix,value in (('',x),('_recall',recall),('_fp',fp)):
                assert abs(value-float(row[stage+suffix]))<1.e-7
        seq=lambda q:[statistics.mean(float(r[q+'_iou']) for r in g if int(r['seed'])==j) for j in seeds]
        left,right=seq('final'),seq('raw')
        finals[row['arm']]=left
        mu,low,high,_=paired(left,right)
        assert all(abs(float(row[c])-v)<1.e-7 for c,v in zip(('mean','lo','hi'),(mu,low,high),strict=True))
        assert sum(l>r for l,r in zip(left,right,strict=True))==int(row['wins'])
        print(arms[row['arm']]['name'],*(round(float(row[col]),3) for col in ('raw','start','final','mean')))
        print('  Pooled IoU, raw and final:', *(round(pooled_mean(stage),3) for stage in ('raw','final')))
        print('  IoU on 41 complete gaps, raw and final:', *(round(complete_mean(stage),3) for stage in ('raw','final')))
    gap=paired(finals[choice.partition('~')[0]],finals['kernel.local'])
    print('Difference from kernel with the same interface, pointwise 95% interval:',
          *(round(x,3) for x in gap[:3]))
    focus=[r for (a,src,seed,k),r in reference.items() if a==choice and k=='NE_264']
    print('NE 264: oil voxels, predicted voxels, hits and IoU:',
          *(round(statistics.mean(float(q[h]) for q in focus),3) for h in ('true','positive','hit','oil')))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path,help='Folder containing primary.csv and transfer records')
    p.add_argument('--primary-only',action='store_true')
    p.add_argument('--archived-readouts',action='store_true',help='Also summarise the shared readouts from the Discussion')
    args=p.parse_args()
    here=Path(__file__).resolve().parent
    methods={q['method']:q for q in index(here/'methods.csv')}
    spec=json.loads((here/'decision.json').read_text(encoding='utf8'))
    primary(args.folder,methods,spec['choice'],spec['seeds'])
    if args.archived_readouts:initialisations(args.folder,methods,spec['choice'],spec['seeds'])
    local_changes(args.folder)
    if not args.primary_only:
        for split in ('pak','diagonal'):transfer(args.folder,methods,spec['seeds'],split,spec['choice'])
        if args.archived_readouts:switches(args.folder,methods,spec['choice'],spec['seeds'])

if __name__=='__main__':main()
