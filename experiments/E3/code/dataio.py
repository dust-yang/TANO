from pathlib import Path
import csv, hashlib, json
import numpy as np
import dataset as ds

ROOT=Path(__file__).resolve().parents[3]
LABELS=ROOT/'outputs'/'annotation_labels'
SEEDS=(1,11,101,1001,2026)
RATIOS=(0,10,25,50,75,100)
HISTORY=25
GROUPS={'supervision':tuple([f'human_{p}' for p in RATIOS if p]+[f'mixed_{p}' for p in RATIOS if p<100]),'response':('raw','TANO','GT')}
MODELS={'supervision':('mlp','rf'),'response':('lstm','tsmixer','dlinear','patchtst','tide','timemixer')}

def records():
    tr=ds.visible_records('ul_train_seen')
    te=ds.visible_records('ul_test_seen')+ds.visible_records('ul_test_unseen')
    assert [sum(r.count for r in rs) for rs in (tr,te)]==[1065,426]
    assert not set(r.rid for r in tr)&set(r.rid for r in te)
    return tr,te

def keys(rs): return [(r.rid,k) for r in rs for k in range(r.count)]

def truth(rs,split):
    out={}
    for r in rs:
        a=ds.load_window_truth(r.rid,split)
        assert len(a)==r.count and np.all((a>=0)&(a<=25))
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
            if k in out or expected.get(k)!=row['split'] or not 0<=v<=25: raise ValueError(f'Invalid label: {k}')
            out[k]=v
    assert set(out)==set(expected)
    return out

def norm_stats(rs):
    return [(float(a.mean()),max(float(a.std()),1e-6)) for a in [np.concatenate([getattr(r,v) for r in rs]) for v in ('x','y')]]

def candidates(rs,norm):
    x,y=zip(*(ds.window(r,k) for r in rs for k in range(r.count)))
    x=(np.asarray(x)-norm[0][0])/norm[0][1]; y=(np.asarray(y)-norm[1][0])/norm[1][1]
    x=np.stack([x[:,25-d:125-d] for d in range(26)],1)
    return np.stack([x,np.broadcast_to(y[:,None,:],x.shape)],-1).astype('f')

def relation_features(a):
    x,y=a[...,0],a[...,1]
    def corr(u,v):
        u=u-u.mean(-1,keepdims=True); v=v-v.mean(-1,keepdims=True)
        return (u*v).mean(-1)/np.maximum(np.sqrt((u*u).mean(-1)*(v*v).mean(-1)),1e-6)
    return np.stack([corr(x,y),corr(np.diff(x,axis=-1),np.diff(y,axis=-1)),((x-y)**2).mean(-1),((np.diff(x,axis=-1)-np.diff(y,axis=-1))**2).mean(-1)],-1).astype('f')

def select_labels(ids,actual,auto,seed,group):
    kind,p=group.split('_'); p=int(p); n=int(np.floor(len(ids)*p/100+.5))
    order=np.random.default_rng(seed+31000).permutation(len(ids)); manual=np.zeros(len(ids),bool); manual[order[:n]]=True
    chosen=np.flatnonzero(manual) if kind=='human' else np.arange(len(ids))
    y=np.array([actual[ids[i]] if manual[i] else auto[ids[i]] for i in chosen],dtype=np.int64)
    return chosen,y,manual[chosen]

def responses(rs,norm,labels=None,length=HISTORY):
    xx,yy,ids=[],[],[]
    for r in rs:
        n=r.count*100; t=np.arange(25,25+n)
        lag=np.repeat([labels[r.rid,k] for k in range(r.count)],100) if labels is not None else np.zeros(n,dtype=int)
        x=(r.x[t-lag]-norm[0][0])/norm[0][1]; y=(r.y[t]-norm[1][0])/norm[1][1]
        xx.append(np.lib.stride_tricks.sliding_window_view(x,length).copy()[...,None]); yy.append(y[length-1:,None])
        ids.extend((r.rid,int(i)) for i in t[length-1:])
    return np.concatenate(xx).astype('f'),np.concatenate(yy).astype('f'),ids

def dump(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
def write_csv(p,rows):
    with Path(p).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row))); w.writeheader(); w.writerows(rows)
