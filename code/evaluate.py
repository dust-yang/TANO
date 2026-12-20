"""Evaluation of saved annotations, separate from training and inference."""
import csv
from pathlib import Path
import numpy as np
from core import load_process_modules


def truth(process, records, split='test'):
    ds = load_process_modules(process).ds
    folder = 'UL_train' if split == 'train' else 'UL_test'
    return {r.rid: ds.load_window_truth(r.rid, folder) for r in records}


def metrics(pred, target):
    errors = []
    for rid,y in target.items():
        p = np.asarray(pred[rid]); y = np.asarray(y)
        if p.shape != y.shape: raise ValueError(f'{rid}: shape mismatch')
        errors.append(p-y)
    e = np.concatenate(errors)
    delta = np.concatenate([np.diff(v) for v in errors])
    return dict(n=len(e), acc=100*float(np.mean(e==0)), mae=float(np.abs(e).mean()),
                rmse=float(np.sqrt(np.mean(e**2))), within1=100*float(np.mean(np.abs(e)<=1)),
                within2=100*float(np.mean(np.abs(e)<=2)), delta_mae=float(np.abs(delta).mean()) if len(delta) else 0.)


def write_rows(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def summary(rows, group=('process','method')):
    out=[]
    for key in sorted({tuple(r[k] for k in group) for r in rows}):
        subset=[r for r in rows if tuple(r[k] for k in group)==key]
        result=dict(zip(group,key)); result['runs']=len(subset)
        for m in ('acc','mae','rmse','within1','within2','delta_mae'):
            a=[r[m] for r in subset]; result[m]=np.mean(a); result[m+'_std']=np.std(a,ddof=1) if len(a)>1 else 0.
        out.append(result)
    return out
