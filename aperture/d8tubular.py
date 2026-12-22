"""A stock DynUNet trained with an additional soft-clDice term on its main output.

This standalone control has the same four-channel inputs and deep supervision
as arch.dynds. It has no pore tree, geodesic layer or structural readout.
"""
import torch
import torch.nn.functional as F
from .d8arch import Model as Direct,prepare,prepare_bank
from .volumes import overlap_loss

CHOICES=('dynds',)

def erosion(x):
    z=-x
    up=F.max_pool3d(z,(3,1,1),1,(1,0,0))
    front=F.max_pool3d(z,(1,3,1),1,(0,1,0))
    across=F.max_pool3d(z,(1,1,3),1,(0,0,1))
    return -torch.stack((up,front,across)).amax(0)

def skeleton(x,n=5):
    sk=torch.zeros_like(x)
    for _ in range(n+1):
        core=erosion(x)
        opened=F.max_pool3d(core,3,1,1)
        rim=F.relu(x-opened)
        sk=sk+(1.-sk)*rim
        x=core
    return sk

def cl_loss(logits,target,valid):
    # Topological precision and sensitivity of softly thinned 3D masks.
    def match(a,b):
        s=skeleton(a)
        return (1.+(s*b).flatten(1).sum(1))/(1.+s.flatten(1).sum(1))
    with torch.autocast(device_type=logits.device.type,enabled=False):
        p=logits.float().sigmoid()*valid
        y=target.float()*valid
        u,v=match(p,y),match(y,p)
        return (1.-2.*u*v/(u+v)).mean()

class Model(Direct):
    def objective(self,x,target):
        y=target>=3
        v=target!=0
        p=self.logits(x)
        assert isinstance(p,list) and len(p)==2
        lo=(2.*overlap_loss(p[0],y,v)+overlap_loss(p[1],y,v))/3.
        return lo+.2*cl_loss(p[0],y,v)

def check():
    import numpy as np
    from scipy.ndimage import minimum_filter,maximum_filter,generate_binary_structure
    torch.manual_seed(15)
    w=torch.rand(2,1,16,13,14)
    a=w.numpy().copy()
    r=np.zeros_like(a)
    for _ in range(6):
        k=minimum_filter(a,footprint=generate_binary_structure(3,1)[None,None],mode='nearest')
        b=maximum_filter(k,size=(1,1,3,3,3),mode='nearest')
        r+=np.maximum(a-b,0.)*(1.-r)
        a=k
    np.testing.assert_allclose(skeleton(w).numpy(),r,rtol=1.e-6)
    y=torch.zeros_like(w,dtype=torch.bool)
    y[:,:,1:-1,6,7]=True
    assert skeleton(y.float()).sum()==y.sum()
    logits=(y.float()-.5)*40.
    assert cl_loss(logits,y,torch.ones_like(y))<1.e-6
    logits[:,:,8,6,7]=-20.
    assert cl_loss(logits,y,torch.ones_like(y))>0.
    v=w.clone().requires_grad_(True)
    cl_loss(v,y,torch.ones_like(y)).backward()
    assert torch.isfinite(v.grad).all() and v.grad.abs().max()>0
    print('soft-clDice: reference morphology, perfect and broken filament, gradients OK.')
