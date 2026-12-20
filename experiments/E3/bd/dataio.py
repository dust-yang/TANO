from pathlib import Path
import csv, hashlib, json
import numpy as np
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'code'/'bd'))
import dataset as ds

LABELS=ROOT/'data'/'downstream_labels'/'bd'
OUTPUT=ROOT/'outputs'/'downstream_bd'
MAX_LAG=ds.MAX_LAG
WINDOW=ds.WINDOW
N_CANDIDATES=MAX_LAG+1
SEEDS=(1,11,101,1001,2026)
RATIOS=(0,10,25,50,75,100)
HISTORY=120
GROUPS={'supervision':tuple([f'human_{p}' for p in RATIOS if p]+[f'mixed_{p}' for p in RATIOS if p<100]),'response':('raw','TANO','GT')}
MODELS={'supervision':('mlp','rf'),'response':('lstm','tsmixer','dlinear','patchtst','tide','timemixer')}

def records():
    tr=ds.visible_records('ul_train_seen')
    te=ds.visible_records('ul_test_seen')+ds.visible_records('ul_test_unseen')
    assert [sum(r.count for r in rs) for rs in (tr,te)]==[1716,454]
    assert not set(r.rid for r in tr)&set(r.rid for r in te)
    return tr,te

def keys(rs): return [(r.rid,k) for r in rs for k in range(r.count)]

def truth(rs,split):
    out={}
    for r in rs:
        a=ds.load_window_truth(r.rid,split)
        assert len(a)==r.count and np.all((a>=0)&(a<=MAX_LAG))
        out.update({(r.rid,k):int(v) for k,v in enumerate(a)})
    return out

def teacher(seed,tr,te,labels=LABELS):
    path=labels/str(seed)/'TANO.csv'
    manifest=json.loads((labels/'manifest.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest[str(seed)]['TANO']['sha256']
    expected={**dict.fromkeys(keys(tr),'train'),**dict.fromkeys(keys(te),'test')}; out={}
    with path.open(newline='',encoding='utf8') as f:
        for row in csv.DictReader(f):
            k=(row['record_id'],int(row['window_idx'])); v=int(row['tau_steps'])
            if k in out or expected.get(k)!=row['split'] or not 0<=v<=MAX_LAG: raise ValueError(f'Invalid label: {k}')
            out[k]=v
    assert set(out)==set(expected)
    return out

def norm_stats(rs):
    return [(float(a.mean()),max(float(a.std()),1e-6)) for a in [np.concatenate([getattr(r,v) for r in rs]) for v in ('x','y')]]

def features(rs,norm):
    # Same four features as E3 (TEP), computed per record to limit memory.
    out=[]
    for r in rs:
        x,y=zip(*(ds.window(r,k) for k in range(r.count)))
        x=(np.asarray(x,dtype='f')-norm[0][0])/norm[0][1]
        y=(np.asarray(y,dtype='f')-norm[1][0])/norm[1][1]
        def corr(u,v):
            u=u-u.mean(-1,keepdims=True); v=v-v.mean(-1,keepdims=True)
            return (u*v).mean(-1)/np.maximum(np.sqrt((u*u).mean(-1)*(v*v).mean(-1)),1e-6)
        d_y=np.diff(y,axis=-1)
        fs=[]
        for lag in range(N_CANDIDATES):
            u=x[:,MAX_LAG-lag:MAX_LAG-lag+WINDOW]; du=np.diff(u,axis=-1)
            fs.append(np.stack([corr(u,y),corr(du,d_y),((u-y)**2).mean(-1),((du-d_y)**2).mean(-1)],-1))
        out.append(np.stack(fs,axis=1))
    return np.concatenate(out).astype('f')

def select_labels(ids,actual,auto,seed,group):
    kind,p=group.split('_'); p=int(p); n=int(np.floor(len(ids)*p/100+.5))
    order=np.random.default_rng(seed+31000).permutation(len(ids)); manual=np.zeros(len(ids),bool); manual[order[:n]]=True
    chosen=np.flatnonzero(manual) if kind=='human' else np.arange(len(ids))
    y=np.array([actual[ids[i]] if manual[i] else auto[ids[i]] for i in chosen],dtype=np.int64)
    return chosen,y,manual[chosen]

def responses(rs,norm,labels=None,length=HISTORY):
    xx,yy,ids=[],[],[]
    for r in rs:
        n=r.count*WINDOW; t=np.arange(MAX_LAG,MAX_LAG+n)
        lag=np.repeat([labels[r.rid,k] for k in range(r.count)],WINDOW) if labels is not None else np.zeros(n,dtype=int)
        x=(r.x[t-lag]-norm[0][0])/norm[0][1]; y=(r.y[t]-norm[1][0])/norm[1][1]
        xx.append(np.lib.stride_tricks.sliding_window_view(x,length).copy()[...,None]); yy.append(y[length-1:,None])
        ids.extend((r.rid,int(i)) for i in t[length-1:])
    return np.concatenate(xx).astype('f'),np.concatenate(yy).astype('f'),ids

def dump(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
def write_csv(p,rows):
    with Path(p).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row))); w.writeheader(); w.writerows(rows)
