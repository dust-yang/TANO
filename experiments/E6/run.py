"""Annotation analysis with reference-label offset calibration."""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from sklearn.feature_selection import mutual_info_regression
from settings import ROOT, SEEDS, model_paths
from core import load_process_modules
from inference import annotate, labels
from evaluate import metrics, truth, write_rows

POLES=(.2,.3,.4,.5,.6,.7,.8,.9,.95)
NAMES=('NCC','TDMI','OE(1)','OE(2)')


def ncc(u,y):
    u=u-u.mean(0); y=y-y.mean()
    return (u.T@y)/np.maximum(np.linalg.norm(u,axis=0)*np.linalg.norm(y),1e-15)


def oe(u,y,order):
    # Constant numerator, stable positive real poles; estimate gain, offset
    # and homogeneous response for each candidate delay by least squares.
    n,d=u.shape; best=np.full(d,np.inf); t=np.arange(n)
    if order==1:
        pairs=((a,None) for a in POLES)
    elif order==2:
        pairs=combinations_with_replacement(POLES,2)
    else:
        raise ValueError('Expected OE order 1 or 2')
    for a,b in pairs:
        f=lfilter([1-a],[1,-a],u,axis=0)
        h=[np.ones(n),a**t]
        if b is not None:
            f=lfilter([1-b],[1,-b],f,axis=0)
            h.append(t*a**t if a==b else b**t)
        q=np.linalg.qr(np.column_stack(h))[0]
        r=y-q@(q.T@y); v=f-q@(q.T@f)
        rss=r@r-(r@v)**2/np.maximum((v*v).sum(0),1e-15)
        best=np.minimum(best,np.maximum(rss,0)/n)
    return -best


def observed(x,y,max_lag):
    u=x[np.arange(max_lag,max_lag+len(y))[:,None]-np.arange(max_lag+1)[None,:]]
    # Continuous-variable nearest-neighbor MI, fixed estimator across both processes.
    mi=mutual_info_regression(u,y,discrete_features=False,n_neighbors=3,random_state=1)
    return np.stack([ncc(u,y),mi,oe(u,y,1),oe(u,y,2)])


def fit_offsets(ds):
    refs={r['id']:int(r['tau_steps']) for r in ds.reference_labels()}
    records=ds.visible_records('dl_train')
    if set(refs)!={r.rid for r in records} or any(r.count!=1 for r in records):
        raise ValueError('Reference records and labels must match one-to-one')
    detail=[]; offsets={}
    for r in records:
        scores=observed(*ds.window(r,0),ds.MAX_LAG)
        for name,score in zip(NAMES,scores):
            p=int(score.argmax()); y=refs[r.rid]
            detail.append(dict(method=name,record=r.rid,truth=y,raw_label=p,error=p-y))
    for name in NAMES:
        e=[r['error'] for r in detail if r['method']==name]
        offsets[name]=int(np.rint(np.median(e)))
    return offsets,detail


def shift_scores(score,offset):
    # New label d corresponds to original evidence at d+offset.
    # No wraparound, extrapolation, or duplicated boundary candidates.
    d=score.shape[1]; source=np.arange(d)+offset
    valid=(source>=0)&(source<d)
    if valid.sum()<2: raise ValueError('Insufficient candidates after calibration')
    out=np.full(score.shape,-np.inf,dtype=float)
    out[:,valid]=score[:,source[valid]]
    return out


def relative(score):
    valid=np.isfinite(score)
    low=np.where(valid,score,np.inf).min(1,keepdims=True)
    span=score.max(1,keepdims=True)-low
    v=np.zeros_like(score)
    np.divide(np.where(valid,score-low,0.),span,out=v,where=valid&(span>0))
    return v


def analyze(name,seed,scores,pred,target):
    ranks=[]; margins=[]; errors=[]; supports=[]; windows=[]
    for rid,y in target.items():
        s=scores[rid]; v=relative(s); p=pred[rid]
        # Stable descending ordering; delay index breaks exact ties consistently.
        order=np.argsort(-s,axis=1,kind='stable'); rank=(order==y[:,None]).argmax(1)+1
        available=np.isfinite(s[np.arange(len(y)),y])
        rank=np.where(available,rank,s.shape[1]+1)
        m=np.sort(s if name=='TANO' else np.where(np.isfinite(s),v,-np.inf),axis=1)
        margin=m[:,-1]-m[:,-2]; err=p!=y
        support=v[np.arange(len(y)),y]
        ranks.extend(rank); margins.extend(margin); errors.extend(err); supports.extend(support)
        windows.extend(dict(method=name,seed=seed,record=rid,window=k,truth=int(t),label=int(a),rank=int(r),true_support=float(su),margin=float(ma)) for k,(t,a,r,su,ma) in enumerate(zip(y,p,rank,support,margin)))
    rank=np.asarray(ranks); err=np.asarray(errors); margin=np.asarray(margins); n=len(rank)
    row=dict(method=name,seed=seed,**metrics(pred,target),mrr=float(np.mean(np.where(rank<=next(iter(scores.values())).shape[1],1/rank,0.))),mean_rank=float(rank.mean()),mean_true_support=float(np.mean(supports)),bias=float(np.mean(np.concatenate([np.asarray(pred[r])-np.asarray(y) for r,y in target.items()]))))
    coverage=[]
    for k in range(1,min(10,next(iter(scores.values())).shape[1])+1):
        cov=100*float(np.mean(rank<=k)); error_cov=100*float(np.mean(rank[err]<=k)) if err.any() else np.nan
        coverage.append(dict(method=name,seed=seed,k=k,coverage=cov,error_coverage=error_cov))
        if k in (1,3,5): row[f'top{k}']=cov; row[f'error_top{k}']=error_cov
    # Low-margin ranking is a review prioritization diagnostic, not calibrated confidence.
    priority=np.argsort(margin,kind='stable'); review=[]
    for fraction in (.05,.1,.2,.3,.5,1.):
        selected=priority[:max(1,int(np.ceil(fraction*n)))]
        review.append(dict(method=name,seed=seed,fraction=fraction,review_error_rate=100*float(err[selected].mean()),errors_covered=100*float(err[selected].sum()/err.sum()) if err.any() else np.nan,remaining_acc=100*float(1-(err.sum()-err[selected].sum())/(n-len(selected))) if len(selected)<n else np.nan,top3_review_ceiling=100*float(1-(err.sum()-np.sum(err[selected] & (rank[selected]<=3)))/n)))
    return row,coverage,review,windows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--process',choices=('tep','bd'),required=True)
    p.add_argument('--models',type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--out',type=Path,default=ROOT/'results/E6')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--e1',type=Path,default=ROOT/'results/E1',help='Reuse E1 evidence output directory')
    a=p.parse_args(); ds=load_process_modules(a.process,a.threads).ds
    records=ds.visible_records('ul_test_seen')+ds.visible_records('ul_test_unseen'); target=truth(a.process,records)
    out=a.out/a.process; out.mkdir(parents=True,exist_ok=True)
    # Fit a single fixed integer offset per estimator on reference labels only.
    offsets,detail=fit_offsets(ds)
    write_rows(out/'calibration_references.csv',detail)
    write_rows(out/'calibration.csv',[dict(method=n,offset=offsets[n],n_ref=len(detail)//len(NAMES),rule='rounded median signed error') for n in NAMES])
    traditional={r.rid:np.stack([observed(*ds.window(r,k),ds.MAX_LAG) for k in range(r.count)],axis=1) for r in records}
    np.savez_compressed(out/'raw_traditional_evidence.npz',**{f'{rid}/{name}':s[i] for rid,s in traditional.items() for i,name in enumerate(NAMES)})
    traditional={rid:np.stack([shift_scores(s[i],offsets[name]) for i,name in enumerate(NAMES)]) for rid,s in traditional.items()}
    rows=[]; coverage=[]; review=[]; windows=[]
    def add(name,seed,scores,pred):
        r,c,v,w=analyze(name,seed,scores,pred,target); rows.append(r); coverage.extend(c); review.extend(v); windows.extend(w)
        print(name,seed,r['acc'],r['top3'],flush=True)
    for i,name in enumerate(NAMES):
        scores={rid:s[i] for rid,s in traditional.items()}; add(name,'fixed',scores,{rid:v.argmax(1) for rid,v in scores.items()})
    np.savez_compressed(out/'traditional_evidence.npz',**{f'{rid}/{name}':s[i] for rid,s in traditional.items() for i,name in enumerate(NAMES)})
    for seed in a.seeds:
        ck, knowledge = model_paths(a.process, seed, a.models); fp=a.e1/a.process/f'seed{seed}'/'test.npz' if a.e1 else None
        if fp and fp.exists():
            with np.load(fp) as z: result={r.rid:{k:z[f'{r.rid}/{k}'] for k in ('actions','probabilities')} for r in records}
        else:
            _,result=annotate(a.process,seed,ck,knowledge,threads=a.threads)
        scores={rid:r['probabilities'] for rid,r in result.items()}; add('TANO',seed,scores,labels(result))
        np.savez_compressed(out/f'TANO_seed{seed}.npz',**scores)
    for name,v in [('runs',rows),('coverage',coverage),('review_priority',review),('windows',windows)]: write_rows(out/f'{name}.csv',v)
    agg=[]
    for method in (*NAMES,'TANO'):
        sub=[r for r in rows if r['method']==method]; r=dict(method=method,runs=len(sub))
        for k in sub[0]:
            if k in ('method','seed','n'):continue
            v=np.array([s[k] for s in sub],float); r[k]=np.nanmean(v) if np.isfinite(v).any() else np.nan; r[k+'_std']=np.nanstd(v,ddof=1) if np.isfinite(v).sum()>1 else 0.
        agg.append(r)
    write_rows(out/'summary.csv',agg)
    review_summary=[]
    for name in (*NAMES,'TANO'):
        for f in (.05,.1,.2,.3,.5,1.):
            sub=[r for r in review if r['method']==name and r['fraction']==f]
            row=dict(method=name,fraction=f,runs=len(sub))
            for k in ('review_error_rate','errors_covered','remaining_acc','top3_review_ceiling'):
                v=np.array([r[k] for r in sub],float); row[k]=float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
            review_summary.append(row)
    write_rows(out/'review_summary.csv',review_summary)

if __name__=='__main__': main()
