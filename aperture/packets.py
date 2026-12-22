"""Path, digest and typed data helpers."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


RUN = ROOT / 'runs'


BC = 'DRP229_Core1'


WF = 'DRP167_FirstWaterflood'


ROCKS = (BC, WF)


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(f):
    with Path(f).open('rb') as g:
        return hashlib.file_digest(g, 'sha256').hexdigest()


def validated(path, h):
    check(digest(path) == h, 'Checksum mismatch: '+str(path))
    return path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def cast(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Path):
        return str(v)
    raise TypeError(type(v))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, default=cast, indent=2, allow_nan=False)
        f.write('\n')
    return digest(path)


def csv_write(path,rows):
    rows=list(rows)
    check(bool(rows),'Refusing an empty result set')
    with Path(path).open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return digest(path)


def csv_read(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def npz(path,**fields):
    check(all(np.asarray(v).dtype.kind!='O' for v in fields.values()),'Only plain arrays.')
    with Path(path).open('xb') as f:
        np.savez_compressed(f, **fields)
    return digest(path)
