"""Architecture dispatch."""
from __future__ import annotations
import importlib
from .d8plain import Simple, needs_dry
from .packets import check


def resolve(arm):
    if '.' not in arm:
        return Simple,None,needs_dry(arm),None
    family,tag=arm.split('.',1)
    check(family.isalnum(),'Invalid family')
    m=importlib.import_module('.d8'+family,__package__)
    check(tag in m.CHOICES,f'Unknown {family} arm {tag}')
    return m.Model,tag,m.needs_dry(tag) if hasattr(m,'needs_dry') else True,m


def new(cfg):
    factory,tag,_,m=resolve(cfg['arm'])
    local=cfg if tag is None else {**cfg,'arm':tag}
    return factory(local)
