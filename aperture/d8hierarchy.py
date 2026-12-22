"""Intervene only on the covariance of the initial two-ended fit.

The path and projection stages still use the observed pore hierarchy.
Each alteration acts on the current crop, including during training.
"""
import numpy as np
from numba import njit
import torch
from torch import nn
from . import d8redis, throat
from .d8crown import (Model as Crown, prepare, prepare_bank, depth, sensor,
                      readout, observable, BAND)

CHOICES = ('perroot', 'independent', 'relink')
LAB_FILES = ('d8redis.py', *d8redis.LAB_FILES)


@njit(cache=True)
def roots(up):
    root = np.empty_like(up)
    for j in range(len(up)-1, -1, -1):
        root[j] = j if up[j] < 0 else root[up[j]]
    return root


@njit(cache=True)
def rotate(idx, root, stop, up):
    out = up.copy()
    i = 0
    while i < len(idx):
        a = idx[i]
        j = i+1
        largest = run = 1
        while j < len(idx):
            b = idx[j]
            if root[a] != root[b] or stop[a] != stop[b] or stop[up[a]] != stop[up[b]]:
                break
            run = run + 1 if up[b] == up[idx[j-1]] else 1
            largest = max(run, largest)
            j += 1
        for k in range(i, j):
            out[idx[k]] = up[idx[i + (k-i+largest) % (j-i)]]
        i = j
    return out


def relink(up, stop):
    root = roots(up)
    edges = np.flatnonzero(up >= 0)
    order = np.lexsort((edges, up[edges], stop[up[edges]], stop[edges], root[edges]))
    out = rotate(edges[order], root, stop, up)
    assert np.all(out[edges] > edges)
    assert np.array_equal(stop[out[edges]], stop[up[edges]])
    assert np.array_equal(roots(out), root)
    assert np.array_equal(np.bincount(out+1), np.bincount(up+1))
    return out


def compress(up, stop):
    """One state for each (root, level), ordered from highest to lowest."""
    top = int(stop.max())
    keys, inverse = np.unique(roots(up).astype(np.int64)*(top+1) + (top-stop),
                              return_inverse=True)
    level = (top-keys % (top+1)).astype('i4')
    parent = np.arange(1, len(level)+1, dtype='i4')
    parent[np.r_[np.diff(keys//(top+1)) != 0, True]] = -1
    lookup = np.r_[inverse.ravel(), -1].astype('i4')
    assert np.array_equal(level[lookup[:-1]], stop)
    return parent, level, lookup


class State(throat.State):
    def alter(self, mode):
        if self.n == 0 or mode == 'actual':
            return self
        if mode == 'perroot':
            up, self.stop, lookup = compress(self.fit.up, self.stop)
            active, X, idx, area, left, right = self.query
            idx = lookup[idx]
            self.fit.node = idx[self.points]
            self.query = active, X, idx, area, left, right
        elif mode == 'independent':
            up = np.full_like(self.fit.up, -1)
        elif mode == 'relink':
            up = relink(self.fit.up, self.stop)
        else:
            raise ValueError(mode)
        self.n = len(self.stop)
        self.fit.up = up
        self.start = np.r_[self.stop, 0].astype('i4')[up]
        assert np.all(self.start < self.stop)
        return self


class Fit(throat.Layer):
    """Same implicit derivative as the tree fit, on a different forest."""
    @staticmethod
    def forward(ctx, x, hyper, desc, dry, observed, band, opt):
        mode, length = opt
        def array(a):
            return a.detach().float().contiguous().cpu().numpy()
        geo, mask = array(desc), array(dry)
        ids = observed.detach().contiguous().cpu().numpy()
        values = array(x).astype('f8')
        ctx.hyper = hyper.detach().cpu().numpy().astype('f8')
        ctx.device = x.device
        ctx.h = []
        learn = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        out = []
        for j in range(len(values)):
            h = State(geo[j], mask[j, 0], ids[j, 0], band, length=length).alter(mode)
            out.append(h.run(*values[j], ctx.hyper[j], learn))
            if learn:
                ctx.h.append(h)
        return torch.as_tensor(np.stack(out), device=x.device)


class Perturbed(Crown):
    def packet(self, x):
        if x.other.size(1) > 5:
            return x.other[:, 5:].float()
        ids, seen, pore, oil = observable(x)
        dry, geo = x.dry.float(), x.other.float()
        d, R, _, _, I = geo.chunk(5, 1)
        _, near = depth(x)
        geom = torch.cat([dry, d/5., R/8., I/8.], 1)
        raw = readout(self.sensor, geom)
        conf = readout(self.weights, torch.cat([geom, seen, pore, oil, near.expand_as(oil)], 1))
        with torch.autocast(device_type=dry.device.type, enabled=False):
            a, w = 1.4*torch.tanh(raw), 1.5*torch.tanh(conf)
            params = self.law()[None].expand(len(dry), -1)
            f = Fit.apply(torch.cat([a, torch.exp(w+near)], 1), params, geo, dry, ids,
                          BAND, (self.intervention, self.length))
            M, L, H = f.chunk(3, 1)
            return torch.cat([a+M+L+H, M, torch.maximum(L,H), torch.minimum(L,H), a, seen*w], 1)


class Model(d8redis.Model):
    def __init__(self, cfg):
        nn.Module.__init__(self)
        self.base, self.mode, self.fixed = 'trend', 'lift', False
        self.network = Perturbed(cfg | dict(arm=d8redis.BASE['trend']))
        self.network.intervention = cfg['arm']
        assert self.network.r == 0. and self.network.mode == 'noaux'
        self.meter = sensor(6)
        self.scale = nn.Parameter(torch.zeros(()))
