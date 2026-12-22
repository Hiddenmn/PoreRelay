"""Neural marks for the end-conditioned aperture process.

An aperture node carries two latent responses per face. Dry geometry selects
a nonnegative unit direction within each branch, rather than a hard pore type.
"""
import math
import torch
from .d8crown import Model as Crown,prepare_bank,prepare,sensor,readout,observable,depth,BAND,overlap_loss
from .marked import Marked
from .d8balance import isolated_tensor
LAB_FILES=('marked.py','d8balance.py','d8route.py','arrival.py')
CHOICES=('lift','fixed','scalar','wet','dry','edge','taper','tied','no_access','unbound',
         'gate','frozen','channel','aux','common','flat')
def angular(x):
    angle=x*(.5*math.pi)
    return torch.cat([angle.cos(),angle.sin()],1)

class Model(Crown):
    def __init__(self,cfg):
        key=cfg['arm']
        setting='p2r0_noaux' if key in ('taper','tied') else 'p0r0_noaux'
        if key=='unbound':
            setting='p0r0_unbound'
        super().__init__(cfg|dict(arm=setting))
        self.mark=sensor(7)
        self.name=key
        if key in ('fixed','scalar','tied','flat'):
            self.mark.requires_grad_(False)
        if key=='frozen':
            self.sensor.requires_grad_(False)
            self.weights.requires_grad_(False)
            self.shape.requires_grad_(False)
    def packet(self,x):
        if x.other.size(1)>5:
            return x.other[:,5:].float()
        ids,seen,pore,oil=observable(x)
        dry=x.dry.float()
        geo=x.other.float()
        d,R,mid,inner,I=geo.chunk(5,1)
        _,near=depth(x)
        base=torch.cat([dry,d/5.,R/8.,I/8.],1)
        raw=readout(self.sensor,base)
        b=torch.cat([base,seen,pore,oil],1)
        conf=readout(self.weights,torch.cat([b,near.expand_as(oil)],1))
        key=self.name
        r=((d-.5)/R.clamp_min(1.)).clamp(.01,.99)
        local=torch.cat([base,r,(R-I)/5.,mid/8.],1)
        m=readout(self.mark,b if key=='wet' else local)
        with torch.autocast(device_type=dry.device.type,enabled=False):
            v=2.5*m.tanh()
            if key in ('dry','wet'):
                h=(v+(r-.5)*.5).sigmoid()
            elif key=='edge':
                h=((d-2.)/2+v).sigmoid()
            else:
                h=(torch.logit(r)+v).sigmoid()
            if key in ('scalar','tied'):
                h=h*0.
            phi=angular(h)
            a=1.4*torch.tanh(raw)
            w=1.5*torch.tanh(conf)
            weight=torch.exp(w+near)
            params=self.law()[None].expand(len(dry),-1)
            fields=geo
            if key=='flat':
                fields=geo.clone()
                fields[:,1:2]=fields[:,4:5]=4.*(d>0).float()
            parts=Marked.apply(torch.cat([a,weight,phi],1),params,fields,dry,ids,BAND)
            M,L,H=parts.chunk(3,1)
            A=a+M+L+H
            if key=='common':L,H=L+H,H*0.
            if key=='gate':
                A=3.*torch.tanh(A/3.)*(d>0.)+A*(d==0.)
            if key!='no_access':
                A=A.masked_fill(isolated_tensor(x),-6.)
            u=h if key=='channel' else seen*w
            return torch.cat([A,M,torch.maximum(L,H),torch.minimum(L,H),a,u],1)
    def predict(self,x):
        z,a=super().predict(x)
        if self.name=='unbound':
            z=z.masked_fill(x.cut(isolated_tensor(x)),-6.)
        return z,a
    def objective(self,x,target):
        z,a=self.predict(x)
        loss=overlap_loss(z,target>=3,target!=0)
        if self.name=='aux':
            loss=loss+.25*overlap_loss(a,target>=3,target!=0)
        return loss
