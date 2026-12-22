"""Competing arrivals in a predicted two-phase field, with aperture-tree budgets."""
from .d8crown import Model as Crown,prepare,prepare_bank,readout,sensor,BAND,overlap_loss
from .d8balance import isolated_tensor
from .elastic import Flex,layout
from .conserve import Redistribute,strata
from .arrival import fronts
from torch.nn.functional import pad
import torch
from torch import nn
LAB_FILES=('arrival.py','elastic.py','conserve.py','d8balance.py','d8route.py')
BASE={'trend':'p2r0_noaux','plain':'p0r0_noaux','native':'p2r0_full',
      'raw':'p2r0_local','curve':'p2r0_curve','fixed':'p2r0_fixed',
      'nooffset':'p2r0_nooffset','noreliability':'p2r0_nosensor',
      'unbounded':'p2r0_unbound','proposal':'p2r0_nocorrect'}
MODES=('learn','free','hard','gate','radius','equal','cost','fixed','unit','nogate',
       'observed','rigid','blind','whole','size','single','phase','nometer','nostatus',
       'bypass','noattr','noresp','flat','open','noangle','plain')
CHOICES=[a+'_'+b for a in BASE for b in MODES]

def arrival_ratio(x,p,k,drift,scale):
    d,R,_,_,I=x.other[:,:5].float().chunk(5,1)
    level=x.cut((R+I)*.5).clamp_max(16.)
    # Each traversal pays a penalty for going through the other phase.
    other=torch.cat([1.-p,p],1)
    zeta=0. if k in ('unit','equal','flat','single') else .35
    c=torch.exp(drift-zeta*level+scale*other)
    o,w=fronts(x,c).chunk(2,1)
    ok=torch.isfinite(o)&torch.isfinite(w)
    logit=(torch.where(ok,w,0.)+.5).log()-(torch.where(ok,o,0.)+.5).log()
    if k!='bypass':
        logit=torch.where(torch.isfinite(o)&~torch.isfinite(w),3.,logit)
        logit=torch.where(torch.isfinite(w)&~torch.isfinite(o),-3.,logit)
    return logit.clamp(-3.,3.)

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.root,k=cfg['arm'].split('_')
        self.tag=k
        self.network=Crown(cfg|dict(arm=BASE[self.root]))
        self.closed=k not in ('nogate','open')
        self.sensing=k not in ('gate','nometer','radius','equal','fixed','single','unit','rigid','open','plain')
        self.repel=k not in ('blind','noresp','radius','equal','gate','unit')
        self.simple=k in ('fixed','single','radius','equal','gate','rigid','open','plain')
        self.proj='exact' if k in ('hard','whole','size','rigid') else 'free' if k in ('free','open') else 'elastic'
        if self.sensing:self.meter=sensor(6)
        if not self.simple:
            self.strength=nn.Parameter(torch.zeros(()))
            if self.repel:self.cross=nn.Parameter(torch.zeros(()))
            if self.proj=='elastic':self.width=nn.Parameter(torch.zeros(()))
    def prepare_full(self,x):
        return self.network.prepare_full(x)
    def forward(self,x):
        return self.network(x)
    def solve(self,x,z,inspect=False):
        k=self.tag
        excl=isolated_tensor(x) if self.closed else torch.zeros_like(x.dry,dtype=torch.bool)
        z=z.masked_fill(x.cut(excl),-7.)
        if k=='gate':return z
        p=z.sigmoid()
        if self.sensing:
            r=x.other[:,:5].float()
            d,R,_,_,I=r.chunk(5,1)
            q=pad(p,(0,0,0,0,BAND,BAND))+(x.observed()>=3).float()
            phase=4.*q*(1.-q)
            if k=='nostatus':phase=torch.zeros_like(q)
            features=torch.cat([x.dry.float(),d/5.,R/8.,I/8.,(d-.5)/R.clamp_min(1.),phase],1)
            with torch.autocast(device_type=z.device.type,dtype=torch.bfloat16,enabled=z.is_cuda):
                drift=1.5*x.cut(readout(self.meter,features)).tanh()
        else:
            drift=z.new_zeros(())
        with torch.autocast(device_type=z.device.type,enabled=False):
            amp=1. if self.simple else self.strength.tanh().exp()
            repel=0. if not self.repel else 1. if self.simple else self.cross.tanh().exp()
            g=amp*arrival_ratio(x,p,k,drift,repel)
            if k=='noattr':g=torch.zeros_like(g)
            if self.proj=='free':
                y=z+g*x.cut(x.other[:,:1]>0)
            elif self.proj=='exact':
                ix=strata(x,excl,k if k in ('whole','size') else 'tree')
                y=Redistribute.apply(z,g,ix)
            else:
                name={'observed':'observed','plain':'constant'}.get(k,'depth')
                ix,par,c=layout(x,excl,name)
                coeff=.25 if self.simple else .25*torch.exp(2.*self.width.tanh())
                y=Flex.apply(z,g,ix,par,c*coeff)
            if inspect:return z,g,y,excl
            return y.masked_fill(x.cut(excl),-7.)
    def objective(self,x,target):
        z,a=self.network.predict(x)
        out=self.solve(x,z)
        loss=overlap_loss(out,target>=3,target!=0)
        if self.root=='native':
            loss=loss+.25*overlap_loss(a,target>=3,target!=0)
        return loss
    def finish(self,x,outputs):
        z=torch.logit(torch.as_tensor(outputs['oil'],device=x.low.device)[None,None],eps=1.e-6)
        y=self.solve(x,z)
        return outputs|dict(oil=y.sigmoid()[0,0].cpu().numpy())
