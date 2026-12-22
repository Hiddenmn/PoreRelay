"""Descriptive analyses conditional on the same fields and training repeats."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev, median
from math import sqrt, isclose
import csv, sys
from scipy.stats import t

CORE = 'redis.trend_lift'
MAIN = CORE+'~front'
CHAIN = 'contrast.chain'
KERNEL = 'kernel.local'

def read(folder, name):
    with (folder/(name+'.csv')).open(newline='',encoding='utf8') as stream:
        return list(csv.DictReader(stream))

def grouped(rows,*cols):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[c] for c in cols)].append(r)
    return groups

def indexed(rows,*cols):
    groups = grouped(rows,*cols)
    assert all(len(v)==1 for v in groups.values())
    return {k:v[0] for k,v in groups.items()}

def interval(values):
    m = mean(values)
    d = t.ppf(.975,len(values)-1)*stdev(values)/sqrt(len(values))
    return m, m-d, m+d

def same(a,b,prefix='',old='',links=False):
    for k in ('positive','hit','union')+(('linked','spurious') if links else ()):
        assert int(a[prefix+k]) == int(b[old+k]),(a['key'],k)
    assert int(a['true']) == int(b['true'])

def iou(r,key=''):
    key1 = key+'iou' if key else 'oil'
    hit,pos,n = int(r[key+'hit']),int(r[key+'positive']),int(r['true'])
    size = n+pos-hit
    assert 0 <= hit <= min(n,pos) and size == int(r[key+'union'])
    x = 100*hit/size
    assert isclose(x,float(r[key1]),abs_tol=1.e-8)
    return x

def average(rows, func):
    by = grouped(rows,'target')
    assert set(by)=={('BC',),('WF',)}
    return mean(mean(func(r) for r in v) for v in by.values())

def seeds_report(base, seeds):
    rows = read(base,'per_repeat')
    cases = {k:{int(r['seed']):float(r['delta']) for r in v}
             for (k,),v in grouped(rows,'control').items()}
    assert len(cases)==20
    for k,points in cases.items():
        assert set(points)==set(seeds)
        d = [points[s] for s in seeds]
        yield k, [interval(d[:3]),interval(d[3:]),interval(d)]

def main_index(base):
    return indexed(read(base,'primary'),'arm','gap','key','seed')

def row_key(m,r):
    return m,r['gap'],r['key'],r['seed']

def starts(base,methods,seeds):
    ref = main_index(base)
    scores = {}
    for m in [MAIN,*methods]:
        by = grouped([r for k,r in ref.items() if k[0]==m and k[1]=='32'],'seed')
        assert len(by)==12
        scores[m] = [average(by[str(k),],iou) for k in seeds]
    for m in methods:
        yield m,mean(scores[m]),interval([a-b for a,b in zip(scores[MAIN],scores[m])])

def common_rule(base,other):
    maps = read(other,'paired_readouts')
    original = indexed(read(base,'initialisations'),'arm','gap','key','seed')
    assert set(indexed(maps,'arm','gap','key','seed'))==set(original) and len(maps)==720
    primary = main_index(base)
    for r in maps:
        iou(r)
        s = original[row_key(r['arm'],r)]
        assert (r['source'],r['target'])==(s['source'],s['target'])
        same(r,s,old='final_')
        if r['arm']==CORE:
            old = primary[row_key(MAIN,r)]
            same(r,old,links=True)
            for f in ('centre','quota','ap','other'):
                assert isclose(float(r[f]),float(old[f]),abs_tol=1.e-6)
    for (name,),rows in grouped(maps,'arm').items():
        y = grouped(rows,'gap')
        assert len(y['32',])==len(y['16',])==72
        long = y['32',]
        scores = {k:average(long,lambda v:float(v[k])) for k in ('oil','centre','quota','ap','other')}
        scores['short'] = average(y['16',],iou)
        for rock,n in [('BC',24),('WF',48)]:
            a = [r for r in long if r['target']==rock]
            assert len(a)==n
            scores[rock+'_pct'] = mean(map(iou,a))
        for f in ('linked','spurious','shared'):
            scores[f] = sum(int(r[f]) for r in long)/12
        assert sum(int(r['real']) for r in long)==42*12
        d = [average(v,lambda r:iou(primary[row_key(MAIN,r)])-iou(r))
             for v in grouped(long,'seed').values()]
        assert len(d)==12
        yield name, scores, interval(d)

def equal_counts(other):
    """Placement under a common count per plane, paired on seed and depth."""
    maps = read(other,'paired_readouts')
    whole = indexed(maps,'arm','gap','key','seed')
    assert len(whole) == 720
    for (arm,gap),rows in sorted(grouped(maps,'arm','gap').items()):
        if arm == CORE:
            continue
        def difference(r):
            fitted = whole[row_key(CORE,r)]
            assert fitted['source'] == r['source'] and fitted['target'] == r['target']
            return float(fitted['quota']) - float(r['quota'])
        by_seed = grouped(rows,'seed')
        by_gap = grouped(rows,'key')
        assert len(by_seed) == 12 and all(len(a)==6 for a in by_seed.values())
        assert len(by_gap) == 6 and all(len(a)==12 for a in by_gap.values())
        contrasts = [average(v,difference) for v in by_seed.values()]
        depths = [mean(map(difference,v)) for v in by_gap.values()]
        other_score = average(rows,lambda r: float(r['quota']))
        yield arm,int(gap),dict(ref=other_score+mean(contrasts),control=other_score,
                                difference=interval(contrasts),
                                seeds_ahead=sum(x>0 for x in contrasts),
                                depths_ahead=sum(x>0 for x in depths))

def sources(base,other):
    ref = main_index(base)
    table = read(other,'sourcefit')
    assert len(indexed(table,'key','seed','condition')) == 6*12*3
    lookup = indexed(table,'key','seed','condition')
    for r in table:
        iou(r)
        if r['condition'] in ('path','local'):
            row = ref[row_key(CORE if r['condition']=='path' else MAIN,r)]
            same(r,row,links=True)
            assert isclose(float(row['ap']),float(r['ap']),abs_tol=1.e-6)
    by_condition = grouped(table,'condition')
    summary = {}
    for (name,),rows in by_condition.items():
        scores = {}
        for (rock,),parts in grouped(rows,'target').items():
            scores[rock] = mean(map(iou,parts))
        scores['overall'] = average(rows,iou)
        scores['ap'] = average(rows,lambda r:float(r['ap']))
        for k in ('real','linked','spurious'):
            scores[k] = sum(int(r[k]) for r in rows)/12
        assert scores['real']==42
        diff = [average(parts,lambda r:iou(lookup[r['key'],r['seed'],'local'])-iou(r))
                for parts in grouped(rows,'seed').values()]
        scores['difference'] = interval(diff)
        scores['positive'] = sum(x>0 for x in diff)
        summary[name] = scores
    return summary

def bodies(other):
    r = read(other,'bodies')
    totals = indexed(read(other,'sourcefit'),'key','seed','condition')
    for (key,seed),parts in grouped(r,'key','seed').items():
        for stage in ('path','local','sourcefit'):
            t = totals[key,seed,stage]
            assert sum(int(h['voxels']) for h in parts) == int(t['true'])
            assert sum(int(h[stage+'_hit']) for h in parts) == int(t['hit'])
    for (region,n),parts in sorted(grouped(r,'target','faces').items()):
        for policy in ('all','interior'):
            items = [v for v in parts if policy=='all' or v['outer']=='0']
            for _,cells in grouped(items,'key','outer').items():
                assert len(cells)==12
                for field in ('voxels','bodies','largest'):
                    assert len({v[field] for v in cells})==1
            denom = sum(int(v['voxels']) for v in items)
            objects = sum(int(v['bodies']) for v in items)
            out = dict(rock=region,faces=int(n),group=policy,n=objects//12,volume=denom//12)
            for stage in ('path','local','sourcefit'):
                out[stage+'_recall'] = 100*sum(int(v[stage+'_hit']) for v in items)/denom
                out[stage+'_body'] = 100*sum(float(v[stage+'_sum_fraction']) for v in items)/objects
            yield out

def changed_maps(base,other):
    """Same interface rule; paired gains and link counts on all starting maps."""
    primary=main_index(base)
    maps=indexed(read(other,'paired_readouts'),'arm','gap','key','seed')
    assert len(maps)==720
    data=[v for v in maps.values() if v['gap']=='32']
    for (k,),part in grouped(data,'arm').items():
        assert len(part)==72
        def initial(r):
            return primary[row_key(k,r)]
        def gain(r):
            return iou(r)-iou(initial(r))
        def ap(r):
            return float(r['ap'])-float(initial(r)['ap'])
        differences=[average(sub,gain) for sub in grouped(part,'seed').values()]
        assert len(differences)==12 and abs(average(part,gain)-mean(differences))<1.e-10
        scores={'gain':interval(differences),'ap':average(part,ap)}
        for name,view in [('original',list(map(initial,part))),('refined',part)]:
            assert sum(int(r['real']) for r in view)==42*12
            for field in ('linked','spurious'):
                scores[name+'_'+field]=sum(int(r[field]) for r in view)/12
        yield k,scores

def hierarchy(base,other):
    ref = main_index(base)
    data = read(other,'covariance')
    alt = indexed(data,'variant','gap','key','seed')
    assert len(alt)==720
    for r in data:
        for stage in ('initial','path','final'):
            iou(r,stage+'_')
        if r['variant'] in ('actual','chain'):
            arm = CORE if r['variant']=='actual' else CHAIN
            same(r,ref[row_key(arm+'~front',r)],'final_')
            if row_key(arm,r) in ref:
                same(r,ref[row_key(arm,r)],'path_')
    for (k,g),rows in grouped(data,'variant','gap').items():
        summary = dict(variant=k,gap=int(g))
        for stage in ('initial','path','final'):
            summary[stage] = average(rows,lambda r:iou(r,stage+'_'))
        def diff(r):
            actual = alt['actual',g,r['key'],r['seed']]
            return iou(actual,'final_')-iou(r,'final_')
        pairs = [average(parts,diff) for parts in grouped(rows,'seed').values()]
        assert len(pairs)==12
        summary['difference'] = interval(pairs)
        summary['positive'] = sum(v>0 for v in pairs)
        yield summary

def movement(base,other):
    ref=main_index(base)
    rows=read(other,'traffic')
    assert len(indexed(rows,'gap','key','seed'))==144
    for r in rows:
        same(r,ref[row_key(MAIN,r)],'branch_read_')
        same(r,ref[row_key(CORE,r)],'branch_')
        for stage in ('before','free','global','branch','free_read','global_read','branch_read'):
            iou(r,stage+'_')
        for mode in ('global','branch'):
            total,fine,root,err=[float(r[mode+'_'+k]) for k in ('total','strata','root','net')]
            assert total>0 and 0<=root<=fine+1.e-7 and fine<=total+1.e-7
            assert abs(err)<2.e-10*int(r['eligible'])
            if mode=='branch':
                assert fine<1.e-9*int(r['eligible'])
    for (gap,),cases in grouped(rows,'gap').items():
        result={'gap':int(gap)}
        for s in ('before','free','global','branch','free_read','global_read','branch_read'):
            result[s]=average(cases,lambda r:iou(r,s+'_'))
        for code in ('strata','root'):
            result[code]=average(cases,lambda r:100*float(r['global_'+code])/float(r['global_total']))
        for code in ('global_total','global_strata','global_root','branch_total'):
            result[code+'_pct']=average(cases,lambda r:100*float(r[code])/int(r['eligible']))
        for step in ('','_read'):
            for alt in ('global','free'):
                values=[average(q,lambda r:iou(r,'branch'+step+'_')-iou(r,alt+step+'_'))
                        for q in grouped(cases,'seed').values()]
                assert len(values)==12
                result['vs_'+alt+step]=interval(values)
        yield result

def balances(other):
    geom = read(other,'geometry')
    checks = read(other,'balance')
    assert len(geom)==12 and len(indexed(checks,'key','seed','gap'))==144
    for r in geom:
        assert int(r['edges'])+int(r['roots'])==int(r['nodes'])
        assert 0<=int(r['changed'])<=int(r['edges'])
    for g in ('32','16'):
        rec = [r for r in geom if r['gap']==g]
        m = [r for r in checks if r['gap']==g]
        assert len(m)==72 and len(rec)==6
        sums = {k:sum(int(r[k]) for r in rec) for k in ('nodes','roots','chain','perroot','edges','changed')}
        gaps = {k:max(float(r[k+'_maximum']) for r in m) for k in ('f64','f32','f16')}
        for key,part in grouped(m,'key').items():
            assert len(part)==12 and len({r['nonempty_components'] for r in part})==1
        assert max(float(r['f64_per_voxel']) for r in m)<2.e-10
        yield dict(gap=g,**sums,**gaps)

def native(base,other):
    rows = read(other,'native_rings')
    assert len(indexed(rows,'arm','source','seed','split','key'))==2880
    initial = indexed([r for r in read(base,'switches') if r['arm'] in (CORE,KERNEL)],
                      'arm','source','seed','key')
    for (split,),v in grouped(rows,'split').items():
        lookup = indexed(read(base,split+'_cases'),'arm','source','seed','key')
        for r in v:
            m,s,t,x = (r[a] for a in ('arm','source','seed','key'))
            main = m==CORE
            same(r,lookup[MAIN if main else m,s,t,x],'full_' if main else 'raw_',links=True)
            if split=='diagonal':
                for k in ('raw','start','full'):
                    same(r,initial[m,s,t,x],k+'_',('final' if k=='full' else k)+'_',True)
            if r['zeros']=='0':
                same(r,r,'full_','valid_',True)
            for k in ('raw','start','full','exclude','valid'):
                iou(r,k+'_')
        for (method,),part in grouped(v,'arm').items():
            count = len(part)//24
            assert count==(12 if split=='pak' else 48)
            for _,g in grouped(part,'key').items():
                assert len(g)==24
                assert len({(r['zeros'],r['real'],r['true']) for r in g})==1
            a = [r for r in part if int(r['zeros'])]
            assert len(a)==24*(2 if split=='pak' else 10)
            for style in ('raw','start','full','exclude','valid'):
                stats = dict(split=split,predictor=method,stage=style,n=count)
                stats['iou'] = mean(iou(r,style+'_') for r in part)
                stats['hits'] = sum(int(r[style+'_linked']) for r in part)/24
                stats['spurious'] = sum(int(r[style+'_spurious']) for r in part)/24
                stats['real'] = sum(int(r['real']) for r in part)//24
                stats['recall'] = 100*stats['hits']/stats['real']
                stats['affected'] = mean(iou(r,style+'_') for r in a)
                stats['zero_codes'] = sum(int(r['zeros']) for r in a)//24
                if style in ('exclude','valid'):
                    def gain(group):
                        return mean(iou(x,style+'_')-iou(x,'full_') for x in group)
                    by_seed = [gain(g) for g in grouped(part,'seed').values()]
                    by_field = [gain(g) for g in grouped(part,'key').values()]
                    assert len(by_seed)==12 and len(by_field)==count
                    stats['change_from_standard'] = interval(by_seed)
                    stats['fields_improved'] = sum(x>0 for x in by_field)
                der = [float(r[style+'_b6'])+2*u*float(r[style+'_b8']) for r in part
                       for u in (0,1)] if style in ('full','exclude','valid') else []
                if der:
                    stats['outer'] = min(der),max(der)
                yield stats

def inheritance(base, other, native_root=None):
    """Two limits for the branch covariance, on the same native voxels as PoreRelay."""
    variants = read(other, 'inheritance')
    gold = [r for r in read(native_root or other, 'native_rings') if r['arm']==CORE]
    reference = indexed(gold,'source','seed','split','key')
    assert len(reference)==1440
    assert len(indexed(variants,'variant','source','seed','split','key'))==2880
    assert {r['variant'] for r in variants}=={'independent','full'}
    for r in variants:
        a=reference[r['source'],r['seed'],r['split'],r['key']]
        assert all(a[k]==r[k] for k in ('true','real','pairs','valid_voxels'))
        for level in ('initial','path','final'):
            iou(r,level+'_')
            assert 0<=int(r[level+'_linked'])<=int(r['real'])
            assert 0<=int(r[level+'_spurious'])<=int(r['pairs'])-int(r['real'])
        r['difference']=iou(a,'full_')-iou(r,'final_')
    for area in ('pak','diagonal'):
        case=indexed(read(base,area+'_cases'),'arm','source','seed','key')
        for r in gold:
            if r['split']==area:
                same(r,case[MAIN,r['source'],r['seed'],r['key']],'full_',links=True)
    for (v,area),rows in grouped(variants,'variant','split').items():
        n=12 if area=='pak' else 48
        assert len(rows)==24*n
        source={}
        for (src,),part in grouped(rows,'source').items():
            assert len(part)==12*n
            source[src]=mean(iou(r,'final_') for r in part)
        runs=grouped(rows,'seed')
        assert len(runs)==12 and all(len(part)==2*n for part in runs.values())
        gaps=grouped(rows,'key')
        assert len(gaps)==n and all(len(part)==24 for part in gaps.values())
        pairs=[mean(r['difference'] for r in part) for part in runs.values()]
        fields=[mean(r['difference'] for r in part) for part in gaps.values()]
        assert isclose(mean(fields),mean(pairs),abs_tol=1e-9)
        by_model=grouped(rows,'source','seed')
        assert len(by_model)==24 and all(len(x)==n for x in by_model.values())
        def pooled(part,prefix):
            return 100*sum(int(r[prefix+'hit']) for r in part)/sum(int(r[prefix+'union']) for r in part)
        controls=[pooled(part,'final_') for part in by_model.values()]
        learned=[pooled([reference[srow['source'],srow['seed'],area,srow['key']]
                         for srow in part],'full_') for part in by_model.values()]
        yield dict(variant=v, split=area, BC=source['BC'], WF=source['WF'],
                   path=mean(iou(r,'path_') for r in rows),
                   final=mean(iou(r,'final_') for r in rows),
                   recall=100*sum(int(r['final_linked']) for r in rows)/sum(int(r['real']) for r in rows),
                   false=sum(int(r['final_spurious']) for r in rows)/24,
                   fields_ahead=sum(d>0 for d in fields),median_difference=median(fields),
                   pooled=mean(controls),pooled_fitted=mean(learned),
                   difference=interval(pairs), positive=sum(d>0 for d in pairs))

def support(more):
    """Sites with and without a local observation in the initial tree model."""
    records=read(more,'support')
    reference=indexed(read(more,'geometry'),'gap','key')
    assert len(indexed(records,'split','gap','key'))==72
    for r in records:
        if r['split']=='test':
            assert r['nodes']==reference[r['gap'],r['key']]['nodes']
        assert sum(int(r[t]) for t in ('direct','elsewhere','unobserved'))==int(r['eligible'])
        assert 0<int(r['eligible'])<=int(r['pore_sites'])<=int(r['gap'])*320**2
    for (area,g),v in grouped(records,'split','gap').items():
        assert len(v)==dict(test=6,pak=12,diagonal=48)[area]
        ans={}
        for field in ('direct','elsewhere','unobserved'):
            def share(r):
                return 100*int(r[field])/int(r['eligible'])
            ans[field]=average(v,share) if area=='test' else mean(map(share,v))
        assert isclose(sum(ans.values()),100.)
        yield area,g,ans

def occupancy(root,more):
    """Measured component volumes and the loss difference on a common support."""
    rows=read(more,'occupancy')
    traffic=indexed(read(more,'traffic'),'key','seed','gap')
    ref=indexed([r for r in read(root,'pores_fraction') if r['arm']==CORE and r['field']=='soft'],
                'key','seed')
    assert len(indexed(rows,'key','seed','gap'))==len(traffic)==144
    for r in rows:
        a=traffic[r['key'],r['seed'],r['gap']]
        for s in ('before','free','global','branch'):
            same(r,a,s+'_',s+'_')
            for stat in ('integrated','roots','strata'):
                name = s+'_'+stat
                total = float(r['level_sites' if stat=='integrated' else 'pore_sites'])
                assert 0 <= float(r[name]) <= total
                r[name]=100*float(r[name])/total
        if r['gap']=='32':
            gold=ref[r['key'],r['seed']]
            for name in ('strata','integrated'):
                assert isclose(r['branch_'+name],float(gold[name]),abs_tol=1.e-6)
        assert 0<int(r['movable'])<=int(r['pore_sites'])<=int(r['level_sites'])
        for k in ('global_loss','branch_loss','kl','count_term'):
            r[k]=float(r[k])/int(r['movable'])
        r['gain']=r['global_loss']-r['branch_loss']
        assert isclose(r['gain'],r['kl']+r['count_term'],abs_tol=1.e-10)
    for (g,),v in grouped(rows,'gap').items():
        data={'gap':int(g)}
        for stat in ('integrated','roots','strata'):
            for name in ('before','free','global','branch'):
                k=name+'_'+stat
                data[k]=average(v,lambda r:r[k])
            data[stat+'_decrease']=interval([average(q,lambda r:r['global_'+stat]-r['branch_'+stat])
                       for q in grouped(v,'seed').values()])
        for k in ('global_loss','branch_loss','kl','count_term','gain'):
            data[k]=interval([average(q,lambda r:r[k]) for q in grouped(v,'seed').values()])
        yield data

def link_ranks(base):
    for area in ('test','pak'):
        raw = read(base,area+'_links')
        idx = indexed(raw,'arm','source','seed')
        first = [r for r in raw if r['arm']==CORE]
        assert len(first)==(12 if area=='test' else 24)
        delta = []
        for (seed,),v in grouped(first,'seed').items():
            assert len(v)==(1 if area=='test' else 2)
            delta.append(mean(float(r['ap'])-float(idx[MAIN,r['source'],seed]['ap']) for r in v))
        assert len(delta)==12
        yield area,interval(delta)

def main(base,archived=False):
    more = base/'followup'
    if archived:
        for row in common_rule(base,more):
            print(row)
        for row in changed_maps(base,more):
            print(row)
        for row in equal_counts(more):
            print('Count-matched IoU (%):',row)
    print('Source and per-gap rules:',sources(base,more))
    for row in bodies(more):
        print(row)
    for row in hierarchy(base,more):
        print(row)
    for row in support(more):
        print('Node observations:',row)
    for row in movement(base,more):
        print(row)
    for area,ci in link_ranks(base):
        print(area,'Link AP, path minus final (points):',ci)
    for row in occupancy(base,more):
        print(row)
    for row in balances(more):
        print(row)
    for row in native(base,more):
        if archived or row['predictor']==CORE:
            print(row)
    for row in inheritance(base,more):
        print(row)
    print('Recounted component, source, visibility and native-grid contrasts.')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',nargs='?',type=Path,default=Path('results'))
    parser.add_argument('--archived-readouts',action='store_true')
    args=parser.parse_args()
    main(args.folder,args.archived_readouts)
