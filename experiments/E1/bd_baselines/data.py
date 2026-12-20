"""Reuse the fixed TANO reader without accessing UL labels during training."""
import os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT.parents[1]/'code'/'bd'))
import dataset as ds

def guard(phase,use_ul=True):
    root=ds.DATA.resolve()
    def audit(event,args):
        if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)): return
        path=Path(os.fsdecode(args[0])).resolve()
        if not path.is_relative_to(root): return
        rel=path.relative_to(root).parts
        allowed=len(rel)>=3 and rel[0]=='semi-synthetic' and rel[1] in (('DL','UL_train') if use_ul else ('DL',)) if phase=='train' else len(rel)>=3 and rel[0]=='semi-synthetic' and rel[1] in ('UL_train','UL_test')
        if phase=='fit':
            allowed=len(rel)>=3 and rel[:2]==('semi-synthetic','UL_train')
        if phase=='train' and len(rel)>=3 and rel[:2]==('labels','DL'):
            allowed=True
        if phase=='train' and rel==('manifest.json',): allowed=True
        if not allowed: raise PermissionError(f'{phase}: {path}')
    sys.addaudithook(audit)

def pack(records):
    arrays,keys=[],[]
    for r in records:
        for k in range(r.count):
            x,y=ds.window(r,k); u=np.zeros((3,len(x)),np.float32)
            u[0]=x; u[1,ds.MAX_LAG:]=y; u[2,ds.MAX_LAG:]=1
            arrays.append(u); keys.append((r.rid,k,0))
    return np.stack(arrays),keys

def normalize(x,norm):
    x=x.copy()
    for c,(mean,std) in enumerate(norm): x[:,c]=(x[:,c]-mean)/max(std,1e-6)
    x[:,1]*=x[:,2]; return x

def load_inference(split,norm):
    names=['ul_train_seen'] if split=='train' else ['ul_test_seen','ul_test_unseen']
    x,keys=pack([r for name in names for r in ds.visible_records(name)])
    assert len(keys)==(1716 if split=='train' else 454)
    return normalize(x,norm),keys
