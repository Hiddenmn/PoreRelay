"""Restore the original separable smoothing while keeping the same objective."""
from . import d8redis
from .d8redis import prepare,prepare_bank
LAB_FILES=('d8redis.py',*d8redis.LAB_FILES)
CHOICES=('filter',)

class Model(d8redis.Model):
    def __init__(self,cfg):
        assert cfg['arm']=='filter'
        super().__init__(cfg|dict(arm='trend_lift'))
        assert self.network.mode=='noaux'
        self.network.r=.1
