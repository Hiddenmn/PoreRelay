"""Context-sensitive latent-to-observation response."""
import torch
from .dual import adjust
from .cavity import apply

def project(x,z,closed,form='both',tilt=None):
    if form=='plain':
        return z
    if form in ('one','wall','purity','dual','adaptive','both','pre','gentle','smooth','contrast','component'):
        feat=form if form in ('one','purity','wall') else 'shell'
        z=adjust(x,z,closed,shrink=.45 if form=='gentle' else .8,
                 feature=feat,tilt=tilt,adaptive=(form=='adaptive'))
    if form in ('read','both','smooth','contrast','component','gentle'):
        response=apply(x,z,closed,1.)
        # Calibrate local evidence only around the predicted interface.
        strength=1.5 if form!='smooth' else 2.5
        if form=='contrast':
            z=z+.5*(response-z).clamp(-4.,4.)
        elif form=='component':
            z=z+strength*torch.tanh(response/3.)
        else:
            z=z+strength*torch.tanh((response-z)/3.)
    return z.masked_fill(x.cut(closed),-7.)
