"""Optional replay from source files on disk. This module makes no network calls.

Aperture inputs use binary pore occupancy, not wet intensities. See SOURCES.md.
"""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from .packets import BC,WF,ROOT,read,check,npz
from .grid import grid,parts

CALIBRATION=read(ROOT/'protocols/affines.json')
RAW=ROOT/'source'


def path(rock,z):
    """Native phase image, in the public eight-code archive layout."""
    bank=RAW/'labels'
    if rock==BC:
        return bank/'Bentheimer'/'core1'/('Core_1_imbFo0_3_45_zoom%03d.png'%z)
    check(rock==WF,'Unknown stack')
    stack=('base','middle')[z//1000]
    return bank/'WF1'/stack/('WF1_%s_1030x1033x1000_16bu%04d.png'%(stack,z%1000))


def source_files(rock,planes,sensitivity=False):
    """Yield only the small field needed from each full dry section."""
    folder=RAW/'dry'
    d=grid(rock)
    y,n=d['dry_bbox_y']
    x,m=d['dry_bbox_x']
    if rock==WF:
        file=folder/'Dry_5um_1030x1033x3051_8b_segmented.raw'
        shape=(3051,1033,1030)
        check(file.stat().st_size==np.prod(shape),'Dry file shape')
        volume=np.memmap(file,dtype='u1',mode='r',shape=shape)
        for z in planes:
            yield np.array(volume[int(z),y:y+n,x:x+m])
    else:
        shape=(216,1950,1950)
        stem='Core1_pore_space_segmented' if sensitivity else 'Core1_dry_merge_aln'
        dtype=np.dtype('u1' if sensitivity else '<u2')
        index=None
        for z in planes:
            i,j=divmod(int(z),216)
            if i!=index:
                f=folder/(stem+'_subvol_%d_uint16_1950_1950_216.raw'%(i+1))
                check(f.stat().st_size==dtype.itemsize*np.prod(shape),'BC dry file length')
                volume=np.memmap(f,dtype=dtype,mode='r',shape=shape)
                index=i
            yield np.array(volume[j,y:y+n,x:x+m])


def load_dry(rock,planes,sensitivity=False):
    d=grid(rock)
    y,x=d['dry_bbox_y'][0],d['dry_bbox_x'][0]
    zs=np.array(sorted(set(map(int,planes))),dtype='i4')
    def pore(x):
        if rock==WF:
            return x==0
        return (x==3) if sensitivity else (x<=CALIBRATION['threshold'])
    data=np.stack([pore(u) for u in source_files(rock,zs,sensitivity)])
    return data,zs,np.array([y,x],dtype='i4')


def calibration(rock,stack,sensitivity=False):
    """Repeat alignment using only independent calibration and verification sections."""
    from .align import fit_stack,validate_stack
    cfg=grid(rock)['subsets'][stack]
    z=[]
    for n in cfg['calibration']+cfg['verify']:
        centre=round(n*cfg['z_scale']+cfg['z_intercept'])
        z.extend(range(centre-6,centre+7))
    if rock==BC and not sensitivity:
        from skimage.filters import threshold_otsu
        data=np.stack(list(source_files(rock,CALIBRATION['positions'])))
        cut=int(threshold_otsu(data))
        check(cut==CALIBRATION['threshold'],'Otsu threshold differs')
        print('Otsu threshold:',cut)
    dry=load_dry(rock,z,sensitivity)
    result=fit_stack(rock,stack,cfg,dry)
    vals=validate_stack(cfg,result,dry)
    fixed=CALIBRATION['BC_sensitivity' if sensitivity else grid(rock)['id']][stack]
    print('Repeated affine:\n',result['matrix'])
    print('Original affine:\n',np.array(fixed))
    for row in vals:
        if row['set']=='verify':
            print(row['native_plane'],'r=%.6f'%row['aligned_corr'],'IoU=%.6f'%row['fluid_support_iou'])


def extract_dry(row,sensitivity=False):
    """Sample at the actual wet sites. The transform is never fitted to this row."""
    from .cohort import prior
    r=row['rock']
    name='BC_sensitivity' if sensitivity else grid(r)['id']
    cfg=grid(r)['subsets'][row['stack']]
    a,b=row['extent']
    start,stop=[round(v*cfg['z_scale']+cfg['z_intercept']) for v in (a,b)]
    d=load_dry(r,range(start-6,stop+7),sensitivity)
    return prior(row,CALIBRATION[name],d)


def sample_labels(row,positions):
    out=[]
    for i in positions:
        f=path(row['rock'],row['z'][int(i)])
        with Image.open(f) as im:
            h=np.asarray(im)
            check(h.shape==tuple(grid(row['rock'])['shape_yx']) and h.dtype==np.uint8 and h.max()<=7,
                  'Native dimensions or label convention differ')
            out.append(h[np.ix_(row['y'],row['x'])])
    return np.stack(out)


def build(row,folder,gap,sensitivity=False):
    from .cohort import section_indices
    check(not sensitivity or row['rock']==BC,'Alternative geometry applies to BC only')
    d=extract_dry(row,sensitivity)
    folder.mkdir(exist_ok=False,parents=True)
    if row['role']=='fit':
        npz(folder/'ids.npz',ids=sample_labels(row,range(len(row['z']))))
        npz(folder/'dry.npz',dry=d)
    else:
        a,_,c=section_indices(len(row['z']),gap)
        npz(folder/'bands.npz',low=sample_labels(row,a),high=sample_labels(row,c),gap=gap)
        npz(folder/'dry.npz',dry=d[a[0]:c[-1]+1])


if __name__=='__main__':
    options={r['key']:r for r in parts()}
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=options)
    p.add_argument('--gap',type=int,choices=(32,16),default=32)
    p.add_argument('--sensitivity',action='store_true')
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument('--out',type=Path)
    m.add_argument('--recalibrate',action='store_true')
    c=p.parse_args()
    r=options[c.key]
    if c.recalibrate:
        check(not c.sensitivity or r['rock']==BC,'Choose a BC stack')
        calibration(r['rock'],r['stack'],c.sensitivity)
    else:
        build(r,c.out,c.gap,c.sensitivity)
