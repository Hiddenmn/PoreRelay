"""Observation containers, crop sampling and overlap-weighted inference."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from .packets import ROCKS, check
from .grid import grid, WIDTH
from .cohort import BAND, GAPS, ZONE
from .volumes import transform, restore


DOM={grid(r)['id']:r for r in ROCKS}


def opposite(rock):
    return ROCKS[1-ROCKS.index(rock)]


def seed_stream(seed,rock,tag=3081):
    return np.random.default_rng([seed,tag,ROCKS.index(rock)])


@dataclass
class Sample:
    """Separate observed bands and optional geometry. Shapes (B,1,z,y,x)."""
    low: torch.Tensor
    high: torch.Tensor
    gap: int
    dry: torch.Tensor|None
    other: torch.Tensor|None=None

    @property
    def span(self):
        return self.gap+2*BAND

    def augmented(self,t):
        def op(a):
            return None if a is None else transform(a,t)
        a,b=op(self.low),op(self.high)
        if t&8:
            a,b=b,a
        return Sample(a,b,self.gap,op(self.dry),op(self.other))

    def observed(self):
        a,b=self.low,self.high
        return torch.cat((a,a.new_zeros((len(a),1,self.gap,*a.shape[-2:])),b),2)

    def cut(self,piece):
        return piece[:,:,BAND:-BAND]

    def tiles(self,coord,edge):
        def crop(x):
            return None if x is None else torch.cat([x[...,a:a+edge,b:b+edge] for a,b in coord],0)
        return Sample(crop(self.low),crop(self.high),self.gap,crop(self.dry),crop(self.other))


def transfer(x,device):
    return torch.as_tensor(x,device=device).unsqueeze(0).unsqueeze(0)


def tape(source,volumes,seed,steps,batch,tile,gaps=GAPS,turn=False):
    """Uniform relative to valid crops; no content-based proposal or replacement."""
    rng=seed_stream(seed,source)
    options={}
    for g in gaps:
        opt=[]
        for name,ids in volumes.items():
            for ax in (range(3) if turn else (0,)):
                dims=np.roll(ids.shape,-ax)
                q=dims-[g+2*BAND,tile,tile]+1
                if min(q)>0:
                    opt.append((name,ax,q,np.prod(q)))
        w=np.array([t[3] for t in opt],dtype=float)
        check(w.sum()>0,'Source does not support requested geometry.')
        options[g]=(opt,w/w.sum())
    result=[]
    while len(result)<steps:
        for g in rng.permutation(gaps):
            if len(result)>=steps:
                break
            o,p=options[g]
            proposals=[]
            for i in rng.choice(len(o),size=batch,p=p):
                r,ax,q,_=o[i]
                z,y,x=rng.integers(q).tolist()
                proposals.append((r,ax,z,y,x,int(rng.integers(16))))
            result.append((int(g),proposals))
    return result


class Bank:
    """Only the source fit slabs enter gradient steps."""
    def draw(self,config):
        return tape(self.source,self.volumes,config['seed'],config['steps'],config['batch'],
                    config['tile'],config['gaps'],config['turn'])

    def batch(self,draw,tile):
        g,rows=draw
        def gather(book):
            if not book:
                return None
            a=[]
            for name,ax,z,y,x,t in rows:
                data=book[name]
                if ax:
                    data=data.movedim((-3,-2,-1),tuple(np.roll([-3,-2,-1],ax).tolist()))
                v=data[...,z:z+g+2*BAND,y:y+tile,x:x+tile]
                a.append(transform(v,t))
            a=torch.stack(a)
            return a.unsqueeze(1) if a.ndim==4 else a
        ids=gather(self.volumes)
        check(ids.shape[-3:]==(2*BAND+g,tile,tile),'Sampling shape mismatch')
        return Sample(ids[:,:,:BAND],ids[:,:,-BAND:],g,gather(self.dry),gather(self.other)),ids[:,:,BAND:-BAND]


def tiling(edge,stride):
    stop=WIDTH-edge
    check(0<=stop and 0<stride<=edge and min(edge,stride)%4==0,'Tiling')
    starts=list(range(0,stop+1,stride))
    if starts[-1]!=stop:
        starts.append(stop)
    return [(a,b) for a in starts for b in starts]


@torch.inference_mode()
def infer(net,obs,edge=128,stride=80,batch=2,tta=(0,),amp=True):
    """Weighted stitching of probabilities, not discrete labels; no target access."""
    coords=tiling(edge,stride)
    score={}
    dev=obs.low.device
    weights=torch.hann_window(edge,periodic=False,device=dev).clamp(min=.01)
    win=weights[:,None]*weights[None,:]
    total=win.new_zeros(WIDTH,WIDTH)
    net.eval()
    for i in range(0,len(coords),batch):
        cells=coords[i:i+batch]
        x=obs.tiles(cells,edge)
        for t in tta:
            with torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=amp):
                pred=net(x.augmented(t))
            for k,val in pred.items():
                p=restore(val.float(),t)
                check(p.shape==(len(cells),1,obs.gap,edge,edge),k+' unexpected output')
                if k not in score:
                    score[k]=win.new_zeros(obs.gap,WIDTH,WIDTH)
                for (u,v),z in zip(cells,p[:,0]):
                    score[k][:,u:u+edge,v:v+edge].addcmul_(z,win)
            for u,v in cells:
                total[u:u+edge,v:v+edge]+=win
    out={k:(s/total).cpu().numpy() for k,s in score.items()}
    check(all(np.isfinite(x).all() for x in out.values()),'Non-finite prediction.')
    return out
