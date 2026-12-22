"""Common prediction API for the observed-band interface study."""
from run import runner,np,torch
from aperture import d8crown
from aperture.interface import Interface,probability
from aperture.d8balance import isolated_tensor
from aperture.conserve import Redistribute,strata,ratio

MODES={'step':1,'quick':4,'half':2,'front':1}
EXTRAS=('flat','planes','fixedfront','driftfront','bypass','majority','cooled','frozen','double')
def parse(arm):
    model,sep,mode=arm.partition('~')
    if sep!='~' or (mode not in MODES and mode not in EXTRAS):raise ValueError(arm)
    return model,mode

def length(g,mode='front'):
    if mode=='step':return 1
    if mode=='double':return g*2
    d=MODES.get(mode,MODES['front'])
    return (g+d-1)//d

def closure(x,base):
    if base.endswith('_noaccess'):
        return torch.zeros_like(x.dry,dtype=torch.bool)
    return isolated_tensor(x)

def adjust(x,p,closed,mode):
    z=torch.logit(p,eps=1.e-6).masked_fill(x.cut(closed),-7.)
    if mode in ('fixedfront','driftfront'):
        g=ratio(x,0.)
        ix=strata(x,closed)
        z=Redistribute.apply(z,g,ix) if mode=='fixedfront' else z+g*(ix.to(g.device)>=0)
    return z.masked_fill(x.cut(closed),-7.).sigmoid()

def initial(raw,x,closed,mode,base):
    p=probability(raw,x)
    if mode in ('fixedfront','driftfront','bypass') or base.startswith(('crown.','arch.','tubular.')):
        p=adjust(x,p,closed,mode)
    return p

def operate(x,raw,base,modes):
    """Reuse the same unquantised initial field across downstream controls."""
    closed=closure(x,base)
    common=[mode for mode in modes if mode in (*MODES,'double')]
    if common:
        p=initial(raw,x,closed,'front',base)
        model=Interface(x,closed)
        limit=max(length(x.gap,k) for k in common)
        for i,pnext in enumerate(model.trace(p,limit)):
            for mode in common:
                if i==length(x.gap,mode):
                    yield mode,pnext[0,0].cpu().numpy().copy()
        del model
    for mode in modes:
        if mode in common:continue
        p=initial(raw,x,closed,mode,base)
        if mode in ('flat','planes','fixedfront','driftfront','bypass'):
            model=Interface(x,closed,linear=mode=='flat',planar=mode=='planes')
            q=model.apply(p,length(x.gap))
        elif mode in ('majority','cooled'):
            # Fixed 26-neighbour fractions, with the same measured padding
            # and active sites as the fitted local conditional.
            from aperture.interface import rings
            model=Interface(x,closed)
            filled=model.obs.clone()
            q=x.cut(filled)
            q.copy_(p)
            for j in range(length(x.gap)):
                u,v=map(x.cut,rings(filled))
                q.copy_(torch.where(model.update,(u if mode=='majority' else (u-.5).mul(10.).sigmoid()),q))
        elif mode=='frozen':
            q=p
        else:
            raise ValueError(mode)
        yield mode,q[0,0].cpu().numpy().copy()

@torch.inference_mode()
def raw_field(net,cfg,x,bypass=False):
    model=net.network if bypass else net
    pred=runner.conditioned_prediction(model,runner.prepare(x,cfg),{**runner.OPTIONS,'amp':x.low.is_cuda})
    if x.other is None or cfg['arm'].startswith(('arch.','tubular.')):
        d8crown.prepare(x,cfg)
    x.other=x.other[:,:5].clone()
    return pred['oil']

@torch.inference_mode()
def predict(net,cfg,x,arm):
    base,mode=parse(arm)
    if base!=cfg['arm']:raise ValueError('Wrong parent model')
    raw=raw_field(net,cfg,x,bypass=mode=='bypass')
    return next(operate(x,raw,base,[mode]))[1]
