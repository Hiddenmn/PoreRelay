"""Matched controls for the constrained geodesic update.
No change to the initial weights, auxiliary objective or crop sequence.
"""
from . import d8redis
from .d8redis import prepare,prepare_bank
from .d8crown import Model as Crown
from .d8span import limited
from torch import nn
LAB_FILES=('d8redis.py',*d8redis.LAB_FILES)
CHOICES=('amplitude','unitgain','pointwise','chain','one','four','uno','cuatro',
         'offset','sensor','fixed','anchor','noanchor','ungated','nobias')
class Model(d8redis.Model):
    def __init__(self,cfg):
        k=cfg['arm']
        key='native' if k in ('uno','cuatro') else 'trend'
        super().__init__(cfg|dict(arm=key+'_lift'))
        self.trial=k
        if k in ('amplitude','unitgain'):
            # Final meter weights are zero at construction. Freezing this
            # meter removes all spatial variation but learns the same gain.
            self.meter.requires_grad_(False)
        if k=='unitgain':self.mode='uniform'
        if k=='pointwise':self.mode='blend'
        if k in ('chain','offset','sensor','fixed','anchor','noanchor','nobias'):
            m={'chain':'curve','offset':'nooffset','sensor':'nosensor','anchor':'nocorrect',
               'fixed':'fixed','noanchor':'noskip','nobias':'local'}[k]
            self.network.mode=m
            if m in ('nooffset','fixed','local'):self.network.sensor.requires_grad_(False)
            if m in ('nosensor','fixed','local'):self.network.weights.requires_grad_(False)
            if m in ('fixed','local'):self.network.shape.requires_grad_(False)
            if m=='nocorrect':self.network.body.requires_grad_(False)
        if k=='ungated':self.mode='noaccess'
        self.n={'one':1,'four':4,'uno':1,'cuatro':4}.get(k)
    def take(self,x):
        return limited(x,self.n) if self.n else x
    def prepare_full(self,x):
        return self.network.prepare_full(self.take(x))
    def objective(self,x,target):
        return super().objective(self.take(x),target)
    def finish(self,x,outputs):
        return super().finish(self.take(x),outputs)
