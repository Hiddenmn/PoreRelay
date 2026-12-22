"""Exposure ablation: conserve only across pore components seen from both sides."""
from .d8redis import prepare,prepare_bank
from .d8crown import BAND,readout
from .d8balance import isolated_tensor
from .conserve import Redistribute,ratio
from .exposed import strata
from . import d8redis
import torch
from torch.nn.functional import pad
LAB_FILES=('d8redis.py',*d8redis.LAB_FILES,'exposed.py')
CHOICES=('lift','amplitude','pointwise','chain','simple','native','smooth','noaccess','path','unit')

class Model(d8redis.Model):
    def __init__(self,cfg):
        kind=cfg['arm']
        family={'native':'native','simple':'base'}.get(kind,'trend')
        action={'path':'path','unit':'euclid','noaccess':'noaccess'}.get(kind,'lift')
        super().__init__(cfg|dict(arm=family+'_'+action))
        self.kind=kind
        if kind=='smooth':self.network.r=.1
        if kind=='chain':self.network.mode='curve'
        if kind=='amplitude':self.meter.requires_grad_(False)

    def apply_field(self,x,z):
        closed=torch.zeros_like(x.dry,dtype=torch.bool) if self.mode=='noaccess' else isolated_tensor(x)
        z=z.masked_fill(x.cut(closed),-7.)
        d,R,mid,_,I=x.other[:,:5].float().chunk(5,1)
        if self.fixed:
            t=z.new_zeros(())
        else:
            phase=pad(z.sigmoid(),(0,0,0,0,BAND,BAND))+(x.observed()>=3).float()
            features=torch.cat([x.dry.float(),d/5.,R/8.,I/8.,(d-.5)/R.clamp_min(1.),phase],1)
            with torch.autocast(device_type=z.device.type,dtype=torch.bfloat16,enabled=z.is_cuda):
                t=1.5*x.cut(readout(self.meter,features)).tanh()
        with torch.autocast(device_type=z.device.type,enabled=False):
            gain=1. if self.fixed else self.scale.tanh().exp()
            u=t if self.kind=='pointwise' else ratio(x,t,0. if self.kind=='unit' else .35)
            q=Redistribute.apply(z,gain*u,strata(x,closed))
            return q.masked_fill(x.cut(closed),-7.)
