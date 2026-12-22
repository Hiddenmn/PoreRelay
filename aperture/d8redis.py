"""Aperture-conditioned phase competition with a constrained response.

The first field estimates how much oil belongs to a component. The second
field specifies where oil is most readily reached, using the two measured
faces in a shared, learned positive metric. All state is re-fitted per gap.
"""
from .d8crown import Model as Crown, prepare, prepare_bank, readout, sensor, overlap_loss, BAND
from .d8cohere import Model as Coherent
from .d8mark import Model as Radial
from .d8balance import isolated_tensor
from .conserve import Redistribute, strata, ratio
from .micro import project
import torch
from torch import nn
from torch.nn.functional import pad
LAB_FILES=('d8balance.py','d8route.py','arrival.py','conserve.py','d8mark.py','marked.py',
           'd8cohere.py','micro.py','dual.py','cavity.py')
BASE={'base':'p0r0_noaux','trend':'p2r0_noaux','native':'p2r0_full','old':'p2r10_full',
      'chain':'p0r0_curve','raw':'p0r0_local','fixed':'p0r0_fixed','nooffset':'p0r0_nooffset',
      'noweight':'p0r0_nosensor','unbound':'p0r0_unbound'}
KINDS=('pure','gate','path','uncentred','whole','slice','size','parent','free','uniform',
       'cal','full','unseen','lift','noaccess','euclid','blend','soft','contact','wide')
CHOICES=[a+'_'+b for a in (*BASE,'coherent','radial','spatial') for b in KINDS]
class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        base,k=cfg['arm'].split('_')
        self.base,self.mode=base,k
        if base in ('coherent','spatial'):
            self.network=Coherent(cfg|dict(arm='adaptive' if base=='coherent' else 'stationary'))
        elif base=='radial':
            self.network=Radial(cfg|dict(arm='lift'))
        else:
            self.network=Crown(cfg|dict(arm=BASE[base]))
        self.meter=sensor(6)
        self.fixed=k in ('gate','pure','path','uncentred','cal','euclid','wide')
        if self.fixed:
            self.meter.requires_grad_(False)
        self.scale=nn.Parameter(torch.zeros(()),requires_grad=not self.fixed and k!='blend')
    def prepare_full(self,x):
        return self.network.prepare_full(x)
    def forward(self,x):
        return self.network(x)

    def apply_field(self,x,z):
        k=self.mode
        if k=='pure':
            return z
        mask=torch.zeros_like(x.dry,dtype=torch.bool) if k=='noaccess' else isolated_tensor(x)
        z=z.masked_fill(x.cut(mask),-7.)
        if k=='gate':
            return z
        d,R,mid,_,I=x.other[:,:5].float().chunk(5,1)
        if self.fixed:
            t=z.new_zeros(())
        else:
            phase=pad(z.sigmoid(),(0,0,0,0,BAND,BAND))+(x.observed()>=3).float()
            if k=='unseen':
                phase=phase*0.
            features=torch.cat([x.dry.float(),d/5.,R/8.,I/8.,(d-.5)/R.clamp_min(1.),phase],1)
            with torch.autocast(device_type=z.device.type,dtype=torch.bfloat16,enabled=z.is_cuda):
                t=1.5*x.cut(readout(self.meter,features)).tanh()
        with torch.autocast(device_type=z.device.type,enabled=False):
            if k in ('cal','full','contact','soft'):
                kind='dual' if k in ('cal','full') else 'both' if k=='contact' else 'gentle'
                z=project(x,z,mask,kind)
            strength=1. if self.fixed else torch.exp(self.scale.tanh())
            if k=='wide':strength=1.75
            if k=='blend':
                u=t
            else:
                u=ratio(x,t,0. if k in ('uniform','euclid') else .35)
            g=strength*u
            if k in ('free','uncentred'):
                out=z+g*x.cut(d>0.)
            else:
                idx=strata(x,mask,k if k in ('size','whole','slice','parent') else 'tree')
                out=Redistribute.apply(z,g,idx)
            return out.masked_fill(x.cut(mask),-7.)
    def objective(self,x,target):
        z,a=self.network.predict(x)
        y=self.apply_field(x,z)
        loss=overlap_loss(y,target>=3,target!=0)
        if self.base in ('native','old'):
            loss=loss+.25*overlap_loss(a,target>=3,target!=0)
        return loss
    def finish(self,x,outputs):
        z=torch.logit(torch.as_tensor(outputs['oil'],device=x.low.device)[None,None],eps=1.e-6)
        y=self.apply_field(x,z)
        return outputs|dict(oil=y.sigmoid()[0,0].cpu().numpy())
