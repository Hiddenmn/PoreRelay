"""Use python -m aperture.runner from the kit root. Each stage has its own inputs."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import argparse
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .packets import ROOT,read,write,digest,validated,check,npz,csv_write
from .cohort import ZONE
from .volumes import runtime
from .d8data import DOM
from .d8learn import train_loop
from .d8study import resolve,new
from .airfit import config,prepare,OPTIONS
from .d8pilot import conditioned_prediction
from .arrays import observations,fit_bank,case
from .learning import STOP

PLAN=read(ROOT/'protocols'/'study.json')
MODULES=PLAN['arms']+['pore_dry',STOP]
DETERMINISTIC=PLAN['analytic']+['analytical']
DEFAULT=PLAN['full']
assert OPTIONS==PLAN['options']


def load_model(folder,device='cuda'):
    """Load parameters from local files, not a serialized Python model."""
    rec=read(folder/'model.json')
    cfg=rec['settings']
    check(cfg['arm'] in MODULES and rec['source'] in DOM,'Unknown model')
    net=new(cfg)
    net.load_state_dict(torch.load(validated(folder/'net.pt',rec['state']),
                                   map_location='cpu',weights_only=True))
    return net.to(device,memory_format=torch.channels_last_3d).eval(),cfg


def train(folder,output,source,arm=DEFAULT,seed=PLAN['seeds'][0],steps=None,device='cuda'):
    """Fit one source, one method and one randomization. No target data."""
    check(arm in MODULES,'No such trainable model')
    opts={} if steps is None else dict(steps=steps)
    cfg=config(arm,seed,**opts)
    factory,_,dry,module=resolve(arm)
    check(not output.exists(),'Choose a fresh output directory')
    output.mkdir(parents=True)
    teacher=None
    if arm.startswith('cascade'):
        aux='pore_dry'
        train(folder,output/'support',source,aux,seed,steps,device)
        teacher,_=load_model(output/'support',device)
    bank=fit_bank(folder,source,dry,device)
    runtime(seed)
    model=new(cfg) if teacher is None else factory(cfg,teacher)
    if module is not None and hasattr(module,'prepare_bank'):
        module.prepare_bank(bank,cfg)
    draws=bank.draw(cfg)
    record=write(output/'draws.json',draws)
    print('Fitting',source,arm,seed,device,len(draws),flush=True)
    history=train_loop(model,bank,draws,cfg,device)
    trace=csv_write(output/'history.csv',history)
    with (output/'net.pt').open('xb') as f:
        torch.save(model.state_dict(),f)
    return write(output/'model.json',dict(settings=cfg,source=source,state=digest(output/'net.pt'),
                                           draws=record,fit=bank.inputs,history=trace))


@torch.inference_mode()
def forecast(observation,output,model=None,rule=None,device='cuda',shift=None,planes=None):
    """One dry array plus the two bands. The reference is not an argument."""
    check((model is None)!=(rule is None),'Use a fitted model OR an analytical rule')
    if planes is not None:
        check(model is not None and shift is None,'Thinning uses source weights on unshifted data')
    if rule is not None:
        check(rule in DETERMINISTIC,'Unknown analytical rule')
    if rule in PLAN['analytic']:
        from .classical import predict
        x=observations(observation,device='cpu',use_dry=True,shift=shift)
        pred={'oil':predict(x,[rule])[rule]}
        method=rule
        source=''
        seed=None
    else:
        if rule=='analytical':
            cfg=config(DEFAULT,0)
            runtime(0)
            network=new(cfg).to(device,memory_format=torch.channels_last_3d).eval()
            source=''
            method=rule
        else:
            network,cfg=load_model(model,device)
            source=read(model/'model.json')['source']
            method=cfg['arm']
        seed=cfg['seed']
        runtime(seed)
        x=observations(observation,device,cfg['reference']!='free',shift)
        if planes is not None:
            from .thinner import ARMS,KEEP,limited
            check(method in ARMS and planes in KEEP and x.gap==32,'Invalid availability experiment')
            x=limited(x,planes)
        opts={**OPTIONS,'amp':device=='cuda'}
        pred=conditioned_prediction(network,prepare(x,cfg),opts)
        if rule=='analytical':
            pred=dict(oil=pred['proposal'])
    check('oil' in pred,'Select an oil model; pore is an intermediate target only.')
    dry_input=digest(observation.with_name('dry.npz')) if x.dry is not None else None
    check(shift is None or dry_input is not None,'Cannot shift an unused dry image')
    output.mkdir(parents=True,exist_ok=False)
    fields={k:np.ascontiguousarray(q[ZONE],dtype=np.float16) for k,q in pred.items()
            if k in ('oil','pore') or (k=='proposal' and method==DEFAULT)}
    for a in fields.values():
        check(np.isfinite(a).all() and 0.<=a.min() and a.max()<=1.,'Invalid probability field')
    receipt=npz(output/'predictions.npz',**fields)
    return write(output/'forecast.json',dict(arm=method,seed=seed,source=source,
            input=digest(observation),dry_input=dry_input,shift=shift,gap=x.gap,prediction=receipt,planes=planes,
            model=digest(model/'model.json') if model else None,device=device))


def evaluate(observation,folder,truth,trial=None,original=None):
    h=read(folder/'forecast.json')
    check(h['input']==digest(observation),'Use matching observations')
    if h.get('dry_input') is not None:
        validated(observation.with_name('dry.npz'),h['dry_input'])
    with np.load(validated(folder/'predictions.npz',h['prediction']),allow_pickle=False) as data:
        fields={k:data[k].astype('f4') for k in data.files}
    if original is not None:
        check(digest(original)==h['input'],'Wrong end bands in baseline geometry')
    q=case(observation if original is None else original,truth)
    arm=h['arm']
    free=arm in ('near','sdf') if arm in DETERMINISTIC else not resolve(arm)[2]
    if trial is not None and h['shift']:
        check(trial==h['shift'],'Wrong displacement trial')
    job=dict(arm=arm,trial=trial or h['shift'] or 'primary')
    if trial is not None and trial!='primary':
        fields={'oil':fields['oil']}
    # The eight-plane oil-count constraint is inapplicable to a thinned observation.
    skip_quota=free or h.get('planes') is not None
    scores,planes=q.evaluate(fields,job,skip_quota)
    write(folder/'metrics.json',dict(values=scores,planes=planes,truth=digest(truth),trial=job['trial'],
                                      forecast=digest(folder/'forecast.json')))
    print('Oil IoU %.4f, central IoU %.4f (percent)'%(scores['oil'],scores['centre']))
    return scores


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='command',required=True)
    fit=subs.add_parser('train')
    fit.add_argument('folder',type=Path,help='root of registered data')
    fit.add_argument('output',type=Path)
    fit.add_argument('--source',choices=DOM,required=True)
    fit.add_argument('--arm',choices=PLAN['arms']+[STOP],default=DEFAULT)
    fit.add_argument('--seed',type=int,default=PLAN['seeds'][0])
    fit.add_argument('--steps',type=int,help='omit for 1400 updates; 4200 for extended DynUNet fits')
    predict=subs.add_parser('predict')
    predict.add_argument('observation',type=Path,help='bands.npz')
    predict.add_argument('output',type=Path,help='new output folder')
    group=predict.add_mutually_exclusive_group(required=True)
    group.add_argument('--model',type=Path,help='folder with model.json and net.pt')
    group.add_argument('--rule',choices=DETERMINISTIC)
    predict.add_argument('--shift',choices='xm xp ym yp zm zp'.split())
    predict.add_argument('--planes',type=int,choices=[1,4],
                         help='With eight-plane weights, use only these innermost labels per side (g32)')
    score=subs.add_parser('score')
    score.add_argument('observation',type=Path)
    score.add_argument('folder',type=Path,help='existing prediction folder')
    score.add_argument('truth',type=Path)
    for p in (fit,predict):
        p.add_argument('--device',choices=('cpu','cuda'),default='cuda' if torch.cuda.is_available() else 'cpu')
    args=vars(parser.parse_args())
    action=args.pop('command')
    torch.set_num_threads(2)
    with threadpool_limits(limits=1,user_api='blas'):
        {'predict':forecast,'train':train,'score':evaluate}[action](**args)


if __name__=='__main__':
    cli()
