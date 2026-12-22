"""Reconstruct a 32-plane interval with a different scope at inference."""
from __future__ import annotations
import argparse
from pathlib import Path
from .runner import load_model, observations, read, digest, write, npz, runtime
from .field import alternative, TREATMENTS
import torch
from threadpoolctl import threadpool_limits


def reconstruct(observation, out, model, mode, device):
    info=read(model/'model.json')
    cfg=info['settings']
    if (cfg['arm'],mode) not in TREATMENTS:
        raise ValueError('No such experiment, choose from '+str(TREATMENTS))
    runtime(cfg['seed'])
    net, settings=load_model(model,device)
    x=observations(observation,device,True)
    p=alternative(net,x,settings,mode)
    out.mkdir(exist_ok=False,parents=True)
    h=npz(out/'predictions.npz',oil=p)
    write(out/'forecast.json',dict(arm=cfg['arm'],seed=cfg['seed'],source=info['source'],
        input=digest(observation),dry_input=digest(observation.with_name('dry.npz')),
        shift=None,gap=x.gap,prediction=h,context=mode,
        model=digest(model/'model.json'),device=device))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('observation',type=Path,help='bands.npz')
    parser.add_argument('out',type=Path,help='new directory')
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--mode',choices=('whole','within'),required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(1):
        reconstruct(**vars(args))
