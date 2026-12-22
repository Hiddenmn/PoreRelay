"""Reference oil coverage by contact with observed planes, evaluated after prediction."""
import numpy as np
from scipy.ndimage import label
from aperture.cohort import ZONE


def census(path, truth, fields):
    with np.load(path, allow_pickle=False) as b:
        lo = b['low'][-1:, ZONE[1], ZONE[2]] >= 3
        hi = b['high'][:1, ZONE[1], ZONE[2]] >= 3
    with np.load(truth, allow_pickle=False) as data:
        oil = data['ids'] >= 3
    vol, n = label(np.concatenate([lo,oil,hi]))
    ids = vol[1:-1]
    length = np.bincount(ids.ravel(), minlength=n+1)
    length[0] = 0
    faces = np.zeros(n+1, 'i4')
    for plane in (vol[0],vol[-1]):
        faces[np.unique(plane)] += 1
    faces[0] = 0
    edge = np.zeros(n+1,bool)
    edge[np.unique(vol[:,(0,-1)])] = True
    edge[np.unique(vol[:,:,(0,-1)])] = True
    outputs = {}
    for stage, prediction in fields.items():
        assert prediction.shape == oil.shape
        hits = np.bincount(ids[prediction >= .5], minlength=n+1)
        hits[0] = 0
        assert np.all(hits <= length)
        outputs[stage] = hits
    assert length.sum() == oil.sum()
    rows = []
    for reach in range(3):
        for border in (False,True):
            group = (faces==reach) & (edge==border) & (length>0)
            count = int(group.sum())
            if count == 0:
                continue
            row = dict(faces=reach, outer=int(border), bodies=count, voxels=int(length[group].sum()),
                       largest=int(length[group].max()))
            for k,v in outputs.items():
                row[k+'_hit'] = int(v[group].sum())
                row[k+'_covered'] = int((v[group]>0).sum())
                row[k+'_sum_fraction'] = float((v[group]/length[group]).sum())
            rows.append(row)
    assert sum(r['voxels'] for r in rows) == oil.sum()
    return rows
