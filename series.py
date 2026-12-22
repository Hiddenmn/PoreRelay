"""Evaluate a neural predictor across the registered fields, by training repeat.

The study checkpoint is the default. Use --models with a directory containing
SOURCE/SEED for other trained predictors. Predictions and evaluation are
separate; --strict additionally compares integer counts to the results archive.
"""
import argparse
import csv
from pathlib import Path
from statistics import mean
from collections import defaultdict

from relay import (SEEDS, OUR, LABEL, runner, check, read, check_variant,
                   predict, score_pak, np, torch, threadpool_limits, ZONE)

def rows(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def selected(args):
    data=rows(args.fields/'fields.csv')
    for split in args.split:
        part=[r for r in data if r['split']==split]
        check(part,'No records for '+split)
        for source in args.source:
            for gap in sorted({int(r['gap']) for r in part}):
                records=[r for r in part if r['source']==source and int(r['gap'])==gap]
                if args.first_field:records=records[:1]
                check(records,'No records for this source')
                yield from records

@torch.inference_mode()
def forecast(args,net,cfg,row):
    b=args.fields/row['bands']
    x=runner.observations(b,args.device,True,None)
    score=predict(net,cfg,x,args.method)
    y=np.ascontiguousarray(score[ZONE],dtype='f2')
    assert y.shape==(x.gap,320,320)
    assert np.isfinite(y).all() and y.min()>=0 and y.max()<=1
    if row['grid']=='pak':
        y=y.astype('f4').reshape(16,2,160,2,160,2).mean((1,3,5),dtype='f4')
    return y

def evaluate(args,row,y):
    bands=args.fields/row['bands']
    ref=args.fields/row['truth']
    if row['grid']=='pak':
        return score_pak(bands,ref,y)
    case=runner.case(bands,ref)
    result,_=case.evaluate({'oil':y.astype('f4')},dict(arm=args.method,trial='primary'),False)
    return result

def index(args):
    mapping={'test':'primary.csv','pak':'pak_cases.csv','diagonal':'diagonal_cases.csv'}
    src={}
    for split in args.split:
        for r in rows(args.results/mapping[split]):
            if r['arm']==args.method:
                q=(split,r['source'],r['key'],int(r['gap']),int(r['seed']))
                assert q not in src
                src[q]=r
    return src

def run(args):
    cases=list(selected(args))
    check(len(set(args.indices))==len(args.indices),'Repeated seed indices')
    check(len({(r['source'],r['bands']) for r in cases})==len(cases),'Repeated fields')
    check(not args.output.exists(),'Use a new output path')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    base=check_variant('predict',args.method)
    cols=['oil','centre','positive','true','hit','union','linked','spurious','missed','shared']
    expected=index(args) if args.strict else None
    results=defaultdict(lambda:defaultdict(list))
    with args.output.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['method','split','source','key','gap','seed',*cols])
        w.writeheader()
        for j in args.indices:
            seed=SEEDS[j]
            for source in args.source:
                path=args.models/source/str(seed)
                info=read(path/'model.json')
                check(info['settings']['arm']==base,'Expected weights for '+base)
                check(info['source']==source and info['settings']['seed']==seed,'Mismatched checkpoint')
                net,cfg=runner.load_model(path,device=args.device)
                runner.runtime(seed)
                for r in cases:
                    if r['source']!=source:continue
                    y=forecast(args,net,cfg,r)
                    d=evaluate(args,r,y)
                    s,k,g=r['split'],r['key'],int(r['gap'])
                    if expected is not None:
                        record=expected[s,source,k,g,seed]
                        for h in cols[2:]:
                            if int(d[h])!=int(record[h]):
                                raise ValueError((s,k,g,source,seed,h,d[h],record[h]))
                    w.writerow(dict(method=args.method,split=s,key=k,source=source,gap=g,seed=seed,
                                     **{h:d[h] for h in cols}))
                    results[s,g][source,seed].append(float(d['oil']))
                    f.flush()
                    print(s,k,g,source,seed,'IoU %.4f'%d['oil'],flush=True)
                del net
                if args.device=='cuda':torch.cuda.empty_cache()
    for (split,g),a in sorted(results.items()):
        score=mean(mean(z) for z in a.values())
        total=sum(len(z) for z in a.values())
        print(LABEL[args.method],split,g,total,'fields including repeats, IoU %.4f%%'%score)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fields',type=Path,default=Path('registered'))
    parser.add_argument('--models',type=Path,default=Path('weights'))
    parser.add_argument('--indices',type=int,nargs='+',default=list(range(12)),choices=range(len(SEEDS)))
    parser.add_argument('--method',choices=[k for k in LABEL if k not in ('clip','nearest')],default=OUR)
    parser.add_argument('--source',nargs='+',choices=['BC','WF'],default=['BC','WF'])
    parser.add_argument('--split',nargs='+',choices=['test','pak','diagonal'],default=['test'])
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--first-field',action='store_true',help='Only the first field per gap length, source and split')
    parser.add_argument('--strict',action='store_true',help='Require exact agreement in integer counts')
    parser.add_argument('--results',type=Path,default=Path('results'))
    args=parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1,user_api='blas'):
        run(args)

if __name__=='__main__':main()
