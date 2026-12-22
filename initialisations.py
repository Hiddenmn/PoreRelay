"""Mechanism probe: supply different starting fields to the same interface rule.

These runs use existing predictions, without refitting the input networks.
The study scores for each named baseline are the untouched raw scores. The
substitutions here test the interface operation, not a new primary comparison.
"""
import argparse, csv
from pathlib import Path
from statistics import mean
from run import runner, torch, np, SEEDS, read, threadpool_limits
from names import DYN, TUBE, LOCAL, CORE
from aperture import d8crown
from aperture.d8balance import isolated_tensor
from aperture.interface import Interface, probability
from aperture.cohort import ZONE
import variant

SOURCES = (DYN, TUBE, LOCAL, 'pool.p2r10_one', CORE)

def decision(q,native=False):
    p = np.ascontiguousarray(q[ZONE], dtype='f2')
    assert p.shape[1:] == (320,320) and np.isfinite(p).all()
    assert 0. <= p.min() <= p.max() <= 1.
    if native:
        assert p.shape[0]==32
        p=p.astype('f4').reshape(16,2,160,2,160,2).mean((1,3,5),dtype='f4')
    return p >= .5

@torch.inference_mode()
def maps(net, cfg, obs, device, native=False):
    x = runner.observations(obs,device,True,None)
    raw = runner.conditioned_prediction(
        net,runner.prepare(x,cfg),{**runner.OPTIONS,'amp':device=='cuda'})['oil']
    # Reconstruct the known dry descriptors for the interface, regardless of
    # which features the network uses. No wet information from the gap.
    del x
    x = runner.observations(obs,device,True,None)
    d8crown.prepare(x,cfg)
    closed = isolated_tensor(x)
    initial = probability(raw,x)
    if cfg['arm'] != CORE:
        initial = initial.masked_fill(x.cut(closed),torch.sigmoid(initial.new_tensor(-7.)).item())
    readout = Interface(x,closed)
    fitted = readout.apply(initial,x.gap)
    assert readout.dim==3
    masks = dict(raw=decision(raw,native),start=decision(initial[0,0].cpu().numpy(),native),
                 final=decision(fitted[0,0].cpu().numpy(),native))
    beta = readout.beta.detach().cpu().tolist()
    assert len(beta)==13
    return masks,beta

def measure(masks, truth):
    with np.load(truth,allow_pickle=False) as data:
        y = data['ids']>=3
    result={'true':int(y.sum())}
    for part,m in masks.items():
        assert y.shape==m.shape
        hit = int(np.count_nonzero(y & m))
        pos = int(m.sum())
        union = pos+result['true']-hit
        for k,v in (('hit',hit),('positive',pos),('union',union),('iou',100.*hit/union)):
            result[part+'_'+k]=v
    return result

def measure_native(masks, bands, y, valid):
    from aperture.measure import patches,connections
    assert y.shape==valid.shape==(16,160,160)
    assert y.dtype==valid.dtype==bool and valid.any() and not (y&~valid).any()
    with np.load(bands,allow_pickle=False) as z:
        lo=z['low'][-1,16:336:2,16:336:2]>=3
        hi=z['high'][0,16:336:2,16:336:2]>=3
    a,b=patches(lo),patches(hi)
    def links(mask):return connections(lo,mask,hi,a,b)
    real=links(y)
    result={'true':int(y.sum()),'real':int(real.sum()),'pairs':real.size}
    for part,pred in masks.items():
        assert pred.shape==y.shape
        m=pred & valid
        hit=int((m&y).sum())
        pos=int(m.sum())
        union=pos+result['true']-hit
        assert union>0
        found=links(m)
        for k,v in (('hit',hit),('positive',pos),('union',union),('iou',100.*hit/union),
                    ('linked',int((real&found).sum())),('spurious',int((~real&found).sum()))):
            result[part+'_'+k]=v
    return result

def observe(net,cfg,bands,truth,source,seed,device,native=False):
    masks,beta = maps(net,cfg,bands,device,native)
    if native:
        with np.load(truth,allow_pickle=False) as data:
            metrics=measure_native(masks,bands,data['oil'].astype(bool),data['valid'].astype(bool))
        key=bands.parent.name
        return dict(arm=cfg['arm'],source=source,seed=seed,key=key,**metrics,
                    **{'b'+str(i):v for i,v in enumerate(beta)})
    base=dict(arm=cfg['arm'],source=source,target=bands.parent.name.split('_')[0],
              seed=seed,key=bands.parent.name,gap=masks['raw'].shape[0])
    assert base['target']!=source and base['gap'] in (16,32)
    return dict(**base,**measure(masks,truth),**{'b'+str(i):v for i,v in enumerate(beta)})

def fields(folder,source,native=False):
    if native:
        split=folder/'diagonal'
        locs=sorted((split/'inputs').glob('*/bands.npz'))
        assert len(locs)==48
        for f in locs:
            yield f,split/'reference'/(f.parent.name+'.npz')
        return
    for g in (32,16):
        split=folder/'test'/f'g{g}'
        locs=sorted((split/'inputs').glob('*/bands.npz'))
        assert len(locs)==6
        for f in locs:
            if not f.parent.name.startswith(source+'_'):
                yield f,split/'reference'/(f.parent.name+'.npz')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--method',choices=SOURCES,required=True)
    ap.add_argument('--models',type=Path,required=True,help='Contains BC/SEED and WF/SEED model directories')
    ap.add_argument('--fields',type=Path,default=Path('registered'))
    ap.add_argument('--off-centre',action='store_true',help='Use the 48 unseen fields in dolomite instead')
    ap.add_argument('--indices',nargs='+',type=int,choices=range(len(SEEDS)),default=list(range(len(SEEDS))))
    ap.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    assert not a.output.exists() and len(a.indices)==len(set(a.indices))
    variant.check_variant('test',a.method)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    rows=[]
    torch.set_num_threads(2)
    with threadpool_limits(1,user_api='blas'):
        for j in a.indices:
            seed=SEEDS[j]
            for source in ('BC','WF'):
                f=a.models/source/str(seed)
                assert read(f/'model.json')['source']==source
                net,cfg=runner.load_model(f,device=a.device)
                assert cfg['arm']==a.method and cfg['seed']==seed
                runner.runtime(seed)
                for obs,truth in fields(a.fields,source,a.off_centre):
                    rows.append(observe(net,cfg,obs,truth,source,seed,a.device,a.off_centre))
                del net
    assert len(rows)==(96 if a.off_centre else 12)*len(a.indices)
    with a.output.open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    if a.off_centre:
        print('Dolomite',*(round(mean(r[k+'_iou'] for r in rows),3) for k in ('raw','start','final')))
        return
    for g in (32,16):
        def weighted(key):
            return mean(mean(r[key] for r in rows if r['gap']==g and r['target']==rock) for rock in ('BC','WF'))
        print(g,*(round(weighted(k+'_iou'),3) for k in ('raw','start','final')))

if __name__=='__main__':
    main()
