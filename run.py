"""Public inference environment. The model and readout modules are unmodified."""
from pathlib import Path
import os
OUT=Path(__file__).resolve().parent
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('NUMBA_CACHE_DIR',str(OUT/'runs'/'jit'))
import numpy as np
import torch
from aperture import runner
from aperture.packets import read,write,digest,check
from aperture.cohort import ZONE
from threadpoolctl import threadpool_limits

registry=read(OUT/'decision.json')
SEEDS=registry['seeds']
ROCKS=('BC','WF')

def guard(split,base):
    check(base in registry['models'],'Unknown training method: '+base)

def register(arm):
    guard('run',arm)
    if arm not in runner.MODULES:
        runner.MODULES=[*runner.MODULES,arm]

forward_tiles=runner.conditioned_prediction

def full_field(model,x,options):
    """Stitch decoder tiles before the cost search, including at tile boundaries."""
    params=dict(options,amp=x.low.is_cuda)
    pred=forward_tiles(model,x,params)
    return model.finish(x,pred) if hasattr(model,'finish') else pred

runner.conditioned_prediction=full_field
