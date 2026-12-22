"""Reconstruct a gap, quantify oil and flag uncertain decisions without a reference.

Run python -m aperture.inspect_volume --help in the extracted package.
"""
from __future__ import annotations
import argparse
import base64
import csv
import os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .packets import check,digest,read,write,csv_write
from .grid import PITCH,CENTRE
from .cohort import ZONE,BAND
from .arrays import observations
from .volumes import runtime
from .runner import load_model,PLAN,DEFAULT
from .airfit import prepare,OPTIONS
from .d8pilot import conditioned_prediction
from .d8span import limited
from .ambiguity import column_totals
from .portgraph import PortGraph,levels
from .measure import connections
from .fluids import phases


def nrrd(path,a,description):
    """Local coordinates. First axis x in NRRD is the fastest array dimension."""
    a=np.asarray(a)
    z,y,x=a.shape
    kind={np.dtype('u1'):'unsigned char',np.dtype('f4'):'float'}[a.dtype]
    spacing=PITCH/1000.
    header=['NRRD0005','# '+description,'# Estimate on the nominal dry-registered grid, local origin.',
            'type: '+kind,'dimension: 3','space dimension: 3',f'sizes: {x} {y} {z}',
            'kinds: domain domain domain',
            f'space directions: ({spacing},0,0) (0,{spacing},0) (0,0,{spacing})',
            'space units: "mm" "mm" "mm"','space origin: (0,0,0)','encoding: raw']
    if kind=='float':header.append('endian: little')
    with path.open('xb') as f:
        f.write(('\n'.join(header)+'\n\n').encode('ascii'))
        f.write(a.astype(a.dtype.newbyteorder('<'),copy=False).tobytes(order='C'))
    return digest(path)


def columns(p,changed,width=64,quota=5):
    """Select with fractional inclusion at ties. Indices start at zero."""
    soft=column_totals(p*(1.-p),width)
    flip=column_totals(changed,width).astype(np.int64)
    registered=column_totals(p>=.5,width).astype(np.int64)
    check(0<quota<=soft.size,'Review budget')
    cutoff=np.partition(soft.ravel(),soft.size-quota)[soft.size-quota]
    equal=(quota-(soft>cutoff).sum())/(soft==cutoff).sum()
    rows=[]
    for i in np.argsort(-soft.ravel(),kind='stable'):
        r,c=np.unravel_index(i,soft.shape)
        y,x=int(r)*width,int(c)*width
        score=float(soft[r,c])
        mass=float(equal) if score==cutoff else float(score>cutoff)
        rows.append(dict(y0=y,x0=x,y1=y+width,x1=x+width,score=score,review_weight=mass,
                         oil=int(registered[r,c]),disputed=int(flip[r,c])))
    check(abs(sum(r['review_weight'] for r in rows)-quota)<1.e-8,'Review weights')
    return rows


HEAD=['low_y','low_x','high_y','high_x','intersection','mean','union','fits_linked',
      'status','critical_score','z','y','x']


def routes(p,all_oil,any_oil,per_fit,graph,lo,hi):
    """Attach a witness to every measured terminal pair, including absent links."""
    ab=graph.ab
    def reach(v):
        return connections(lo,v,hi,*ab)
    lower,upper=reach(all_oil),reach(any_oil)
    mean=reach(p>=.5)
    count=np.stack(per_fit).sum(axis=0)
    check(not ((lower&~mean)|(mean&~upper)).any(),'Path interval')
    check(not (lower&(count!=len(per_fit))).any() and not ((count>0)&~upper).any(),'Fit path')
    summary=dict(total=int(mean.size),connected=int(mean.sum()),stable_yes=int(lower.sum()),
                 stable_no=int((~upper).sum()),sensitive=int((upper^lower).sum()),
                 nonunanimous=int(((count>0)&(count<len(per_fit))).sum()))
    if not mean.size:return summary,[]
    ids=graph.contacts(p)
    crit=levels(p,ids)
    check((ids>=0).all() and np.array_equal(crit>=.5,mean),'Invalid path threshold')
    records=[]
    for i,j in np.ndindex(mean.shape):
        a,b=np.unravel_index(ab[0][i],lo.shape),np.unravel_index(ab[1][j],hi.shape)
        coord=np.unravel_index(ids[i,j],p.shape)
        state='yes' if lower[i,j] else 'no' if not upper[i,j] else 'sensitive'
        records.append([*a,*b,int(lower[i,j]),int(mean[i,j]),int(upper[i,j]),int(count[i,j]),
                        state,float(crit[i,j]),*coord])
    return summary,records


def produce(folder,fields,dry,lo,hi,metadata):
    """Write all maps from oil scores, measured faces and the registered dry grid."""
    check(not folder.exists(),'Choose an unused output directory')
    check(dry.shape[1:]==(320,320) and len(dry) in (16,32),'Expected a 320 by 320 output field')
    check(dry.shape[1:]==lo.shape==hi.shape and lo.dtype==hi.dtype==bool,'Faces do not match')
    graph=PortGraph(lo,hi,len(dry),minimum=4)
    check(len(graph.ab[0])*len(graph.ab[1])<=100000,'Too many face pairs for review; use runner.predict')
    qs=[]
    links=[]
    for a in fields:
        a=np.asarray(a,dtype='f4')
        check(a.shape==dry.shape and np.isfinite(a).all() and a.min()>=0 and a.max()<=1,'Invalid prediction')
        qs.append(a)
        links.append(connections(lo,a>=.5,hi,*graph.ab))
    check(bool(qs),'At least one volume is required')
    p=np.stack(qs).mean(0,dtype='f4')
    low=np.minimum.reduce(qs)>=.5
    high=np.maximum.reduce(qs)>=.5
    changed=low^high
    labels=phases(p,dry)
    report,records=routes(p,low,high,links,graph,lo,hi)
    folder.mkdir(parents=True)
    files={}
    for name,arr,description in [('score',p,'Mean oil score across the supplied fits'),
        ('phase',labels,'1 solid, 2 water, 3 oil; water from dry geometry after assigning oil'),
        ('change',changed.astype('u1'),'1 if at least two fitted networks assign different oil masks')]:
        files[name+'.nrrd']=nrrd(folder/(name+'.nrrd'),arr,description)
    files['columns.csv']=csv_write(folder/'columns.csv',columns(p,changed))
    with (folder/'paths.csv').open('x',encoding='utf-8',newline='') as fp:
        f=csv.writer(fp)
        f.writerow(HEAD);f.writerows(records)
    files['paths.csv']=digest(folder/'paths.csv')
    profile=[]
    for z,a in enumerate(labels):
        solid,water,oil=np.bincount(a.ravel(),minlength=4)[1:].tolist()
        profile.append(dict(z=z,solid=solid,water=water,oil=oil,oil_nl=oil*PITCH**3/1.e6,
                            oil_disputes=int(changed[z].sum())))
    files['profile.csv']=csv_write(folder/'profile.csv',profile)
    ns,nw,no=np.bincount(labels.ravel(),minlength=4)[1:].tolist()
    check(no==sum(row['oil'] for row in profile),'Oil volume')
    info=dict(metadata,grid_um=PITCH,shape_zyx=list(labels.shape),context_xy=CENTRE,fits=len(qs),
              faces_zyx=base64.b64encode(np.packbits(np.stack([lo,hi]),bitorder='little')).decode('ascii'),
              solid=ns,water=nw,oil=no,oil_nl=no*PITCH**3/1.e6,oil_fraction=no/(no+nw) if no+nw else None,
              disagreement_sites=int(changed.sum()),paths=report,
              interpretation='Estimates at the nominal image scale. Stability is across supplied fits only.',
              files=files)
    write(folder/'summary.json',info)
    return info


@torch.inference_mode()
def reconstruct(observation,bank,output,seeds=None,device='cpu',planes=8):
    """The only data inputs are bands.npz and the dry.npz next to it."""
    check(not output.exists(),'Please specify a new output directory')
    seeds=PLAN['seeds'] if seeds is None else seeds
    check(len(set(seeds))==len(seeds) and len(seeds)>0,'Expected distinct seeds')
    check(planes in (1,4,8),'Expected 1, 4 or 8 labels per side')
    datum=observations(observation,device,use_dry=True)
    check(planes==8 or datum.gap==32,'Use the 32-plane protocol for thinning')
    d=datum.dry[0,0].cpu().numpy()[BAND:-BAND][ZONE]
    lo,hi=[a.cpu().numpy()[ZONE[1:]]>=3 for a in (datum.low[0,0,-1],datum.high[0,0,0])]
    meta=dict(method=DEFAULT,planes=planes,device=device,weights={},
              bands=digest(observation),dry=digest(observation.with_name('dry.npz')))
    def stream():
        for seed in seeds:
            md=bank/(DEFAULT+'_'+str(seed))
            net,cfg=load_model(md,device)
            source=read(md/'model.json')['source']
            check(cfg['arm']==DEFAULT and cfg['seed']==seed and
                  source==meta.setdefault('source',source),'Unexpected model or mix of specimens')
            meta['weights'][str(seed)]=digest(md/'model.json')
            runtime(seed)
            x=limited(datum,planes)
            pred=conditioned_prediction(net,prepare(x,cfg),dict(OPTIONS,amp=device=='cuda'))
            yield np.ascontiguousarray(pred['oil'][ZONE],dtype='f2')
            del net,x,pred
    return produce(output,stream(),d,lo,hi,meta)


def verify():
    import tempfile
    from .ambiguity import bounds
    # Through-going terminals, a tied bottleneck and a broken path.
    fields=np.zeros((3,16,320,320),dtype='f4')
    fields[:,:,:,10]=.625
    fields[1,6,:,10]=.125
    fields[2,6,:,10]=.75
    fields[:,7:9,36:45,78:89]=.6875
    dry=np.ones_like(fields[0])
    lo=np.zeros((320,320),bool)
    lo[:4,10]=True
    hi=lo.copy();hi[20:25,80]=True
    with tempfile.TemporaryDirectory() as target:
        folder=Path(target)/'case'
        r=produce(folder,fields,dry,lo,hi,{})
        check(r['paths']==dict(total=2,connected=1,stable_yes=0,stable_no=1,sensitive=1,
                              nonunanimous=1),'Synthetic routes')
        low,high,left,right,table=bounds(fields>=.5,lo,hi)
        check(r['paths']['stable_yes']==int(left.sum()) and r['paths']['stable_no']==int((~right).sum()),
              'Connection status')
        check(r['disagreement_sites']==320 and r['oil']==16*320+2*9*11,'Phase count')
        check(np.isclose(sum(x['review_weight'] for x in columns(dry,dry>0)),5.),'Uniform tie')
        for name,expected,dtype in [('score',fields.mean(0),'<f4'),('phase',phases(fields.mean(0),dry),'u1'),
                                    ('change',low^high,'u1')]:
            h,body=(folder/(name+'.nrrd')).read_bytes().split(b'\n\n',1)
            check(b'sizes: 320 320 16' in h and np.array_equal(np.frombuffer(body,dtype).reshape(dry.shape),expected),
                  'Volume order')
        info,empty=routes(fields[0],low,high,[np.empty((0,0),dtype=bool)],
                          PortGraph(lo&False,lo&False,len(dry)),lo&False,lo&False)
        check(not empty and not info['total'],'No retained patches')
        print('Oil, water, path and review exports verified')


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('observation',type=Path,help='bands.npz with adjacent dry.npz')
    arg.add_argument('bank',type=Path,help='weights/BC or weights/WF, not their parent')
    arg.add_argument('output',type=Path,help='new destination')
    arg.add_argument('--seeds',nargs='+',type=int)
    arg.add_argument('--planes',type=int,choices=(1,4,8),default=8)
    arg.add_argument('--device',choices=('cpu','cuda'),default='cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(2)
    with threadpool_limits(1):
        record=reconstruct(**vars(arg.parse_args()))
    print('Oil voxels:',record['oil'],'Nominal oil volume (nL):',round(record['oil_nl'],3))
    print('Paths:',record['paths'])
    print('See summary.json and INSPECTION.md for interpretation.')
