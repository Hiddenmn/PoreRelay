"""Register local eight-ID contours to a dry pore volume using calibration planes only.

Coordinates returned by the model are in absolute zero-based (z,y,x) DRP/BGS indices.
The geometry of the observed wet contour is used without identifying the oil phase."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from PIL import Image
import torch
from .packets import check, digest
from .grid import grid


from .native import path
def apply_grid(transform,coords):
    """Column vectors of native positions to continuous indices on dry prior."""
    a=np.array(transform)
    return (a[:,:3]@coords.reshape(3,-1)+a[:,3:]).reshape(coords.shape)


def base(rock,cfg):
    s=grid(rock)['native_um']/grid(rock)['dry_um']
    return np.column_stack((np.eye(3)*s,[cfg['z_intercept'],*cfg['yx_origin']]))


def objective(vol,points,observed):
    """Small rotational and translational correction shared across a whole scanner stack."""
    def f(vec):
        theta=torch.tensor(vec,dtype=torch.float32,device=vol.device,requires_grad=True)
        u,v,w=theta[3:6]/300.
        z=0*u
        omega=torch.stack((z,-w,v,w,z,-u,-v,u,z)).reshape(3,3)
        scale=1+theta[6]/300.
        M=torch.matrix_exp(omega)*scale-torch.eye(3,device=vol.device)
        rhs=torch.einsum('ij,bjk->bik',M,points['rel'])+theta[:3][None,:,None]+points['zero']
        xyz=2*rhs/points['dim']-1
        grid_tensor=xyz.flip(1).transpose(1,2)[:,None,None]
        val=torch.nn.functional.grid_sample(vol,grid_tensor,align_corners=True,mode='bilinear',
                                             padding_mode='border')[:,0,0,0]
        v0=val-val.mean(1,keepdim=True)
        corr=torch.nn.functional.cosine_similarity(v0,observed,dim=1)
        # Maps giving small reliable corrections priority over extremely large shears.
        loss=1.-corr.mean()+1.e-5*(theta*theta).sum()
        loss.backward()
        return loss.item(),theta.grad.detach().cpu().numpy().astype(float)
    opt=minimize(f,np.zeros(7),method='L-BFGS-B',jac=True,
                 bounds=[(-3,3)]*3+[(-1.7,1.7)]*3+[(-1.2,1.2)],options={'maxiter':65,'ftol':2e-9,'gtol':3e-6})
    return opt


def stack_patches(rock,cfg,rockdata,planes):
    d=grid(rock)
    dry,z,yx=rockdata
    patches=[];orig=[];points=[];measured=[];images=[]
    for n in planes:
        check(n in cfg['calibration']+cfg['verify'],'Only registration-specific slices may be opened')
        centre=round(cfg['z_intercept']+n*cfg['z_scale'])
        idx=int(z.searchsorted(centre))
        check(np.array_equal(z[idx-6:idx+7],np.arange(centre-6,centre+7)),'Unsafe dry neighborhood')
        block=gaussian_filter(dry[idx-6:idx+7].astype('f4'),(.55,1.30,1.30))
        patches.append(block)
        orig.append([centre-6,*yx])
        labels=np.asarray(Image.open(path(rock,n)))
        check(labels.shape==tuple(d['shape_yx']) and int(labels.max())<=7,'Unrecognized labels')
        occ=(labels>=2).astype('f4')
        r=d['native_um']/d['dry_um']
        values=gaussian_filter(occ,1.30/r)
        h=np.rint((np.arange(150)-74.5)*2.8/r+(labels.shape[0]-1)/2).astype(int)
        w=np.rint((np.arange(150)-74.5)*2.8/r+(labels.shape[1]-1)/2).astype(int)
        Y,X=np.meshgrid(h,w,indexing='ij')
        m=np.stack([np.full_like(Y,n),Y,X]).reshape(3,-1)
        p=apply_grid(base(rock,cfg),m)
        measured.append(values[Y,X].ravel())
        points.append(p)
        images.append((n,m,labels[Y,X].ravel(),values[Y,X].ravel(),p))
    return np.stack(patches),np.array(orig),np.stack(points),np.stack(measured),images


def fit_stack(rock,stack,cfg,dry):
    planes=cfg['calibration']
    patches,origin,points,measured,_=stack_patches(rock,cfg,dry,planes)
    gpu='cuda' if torch.cuda.is_available() else 'cpu'
    def ten(x):
        return torch.as_tensor(x,device=gpu,dtype=torch.float32)
    center=points.mean((0,2))[:,None]
    vol=ten(patches[:,None])
    g=dict(rel=ten(points-center[None]),zero=ten(points-origin[:,:,None]),dim=ten((np.array(patches.shape[1:])-1)[None,:,None]))
    obs=ten(measured-measured.mean(1,keepdims=True))
    opt=objective(vol,g,obs)
    from scipy.spatial.transform import Rotation
    M=Rotation.from_rotvec(opt.x[3:6]/300).as_matrix()*(1+opt.x[6]/300)
    b=base(rock,cfg)
    affine=M@b
    affine[:,3]+=opt.x[:3]+(np.eye(3)-M)@center[:,0]
    check(np.isfinite(opt.fun) and np.allclose(np.linalg.det(M),1,atol=.02),'Unreasonable transformation')
    return dict(rock=rock,stack=stack,method='single bounded 3D similarity per stack; normalized correlation',
                fit_planes=planes,fit_digest={i:digest(path(rock,i)) for i in planes},nominal=b,
                matrix=affine,theta=opt.x,nit=opt.nit,message=str(opt.message),objective=float(opt.fun))


def validate_stack(cfg,reg,dd):
    rock=reg['rock']
    patches,origin,_,_,images=stack_patches(rock,cfg,dd,cfg['verify']+cfg['calibration'])
    scores=[]
    for area,start,im in zip(patches,origin,images,strict=True):
        i,m,phase,liquid,orig=im
        coords=apply_grid(reg['matrix'],m)
        check(((coords-start[:,None])>=0).all() and
              ((coords-start[:,None])<=np.array(area.shape)[:,None]-1).all(),'Moved beyond local measurement')
        fields=[map_coordinates(area,v-start[:,None],order=1) for v in (orig,coords)]
        p0,p1=[np.corrcoef(liquid,a)[0,1] for a in fields]
        z=int(dd[1].searchsorted(start[0]))
        prior=map_coordinates(dd[0][z:z+13].astype('f4'),coords-start[:,None],order=1)
        y=(phase>=2); available=prior>=.5
        exact=np.count_nonzero(y&available)/np.count_nonzero(y|available)
        scores.append(dict(rock=rock,stack=reg['stack'],native_plane=i,
                           set='verify' if i in cfg['verify'] else 'calibration',
                           nominal_corr=p0,aligned_corr=p1,fluid_support_iou=exact,
                           fluid_recall=(available&y).sum()/max(y.sum(),1),dry_mean=prior.mean(),wet_mean=y.mean(),
                           sha=digest(path(rock,i))))
    return scores
