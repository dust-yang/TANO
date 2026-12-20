import argparse
import hashlib
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / 'baselines'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
from common import read, dump, csvwrite, load, setup, metrics
from data import ds, guard, load_inference


def predictions(keys, values, split):
    if not np.isfinite(values).all() or len(keys)!=len(values): raise ValueError('Invalid predictions')
    return [dict(split=split,record_id=rid,window_idx=k,mode=m,raw_tau=float(p),
                 tau_steps=int(np.clip(np.floor(p+.5),0,ds.MAX_LAG))) for (rid,k,m),p in zip(keys,values)]


def infer(job,run):
    import torch
    from candidate import CandidateTCN, CandidateRegression
    from siamese import model as siam_model
    from train import predict
    guard('infer'); dev=setup(job['seed'],job['device'],job['threads']); ck=load(run/'checkpoint.pt'); c=ck['config']; method=c['method']
    if c['fold']!=0: raise ValueError('Inference requires full DL checkpoint')
    if method=='timesiam_fine': net=siam_model()
    elif method in ('tcn','mt'): net=CandidateTCN(16,.1)
    else: net=CandidateRegression(**ck['extra'],dropout=.05 if method=='hpl' else .1,ranking=method=='rcus')
    net=net.to(dev); net.load_state_dict(ck['models'].get('teacher',ck['models']['net'])); rows=[]
    for split in ('train','test'):
        x,keys=load_inference(split,ck['norm']); p=predict(net,torch.tensor(x,device=dev),method in ('tcn','mt','timesiam_fine'),job.get('infer_batch',4)); rows.extend(predictions(keys,p,split))
    write_predictions(run,rows)


def write_predictions(run,rows):
    csvwrite(run/'predictions.csv',rows)
    dump(run/'inference.json',{'sha256':hashlib.sha256((run/'predictions.csv').read_bytes()).hexdigest()})


def evaluate(run):
    import csv
    f=run/'predictions.csv'
    if hashlib.sha256(f.read_bytes()).hexdigest()!=read(run/'inference.json')['sha256']: raise ValueError('Predictions changed')
    with f.open(newline='',encoding='utf-8') as fp: rows=list(csv.DictReader(fp))
    cache={}; seen=set()
    for r in rows:
        for k in ('window_idx','mode','tau_steps'): r[k]=int(r[k])
        r['raw_tau']=float(r['raw_tau']); key=(r['split'],r['record_id']); idx=(*key,r['window_idx'])
        if idx in seen: raise ValueError('Duplicate window')
        seen.add(idx)
        if key not in cache: cache[key]=ds.load_window_truth(key[1],'UL_train' if key[0]=='train' else 'UL_test')
        r['truth']=int(cache[key][r['window_idx']])
    rows.sort(key=lambda r:(r['split'],r['record_id'],r['window_idx']))
    groups={'train/all':[r for r in rows if r['split']=='train'],'test/all':[r for r in rows if r['split']=='test']}
    assert [len(g) for g in groups.values()]==[1716,454]
    csvwrite(run/'evaluated_predictions.csv',rows); out={k:metrics(v) for k,v in groups.items()}; dump(run/'metrics.json',out)
    if os.environ.get('TANO_PLOTS') == '1':
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(8,3,figsize=(13,18),sharey=True)
        for ax,rid in zip(axes.flat,dict.fromkeys(r['record_id'] for r in groups['test/all'])):
            seq=[r for r in groups['test/all'] if r['record_id']==rid]; ax.plot([r['truth'] for r in seq],label='Truth'); ax.plot([r['tau_steps'] for r in seq],label='Prediction'); ax.set_title(rid.split('_seed')[0]); ax.set_ylim(-1,ds.MAX_LAG+1)
        axes.flat[0].legend(); fig.supxlabel('Window'); fig.supylabel('Delay (steps)'); fig.tight_layout(); fig.savefig(run/'test_paths.png',dpi=150); plt.close(fig)
    print(out,flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('phase',choices=['train','infer','evaluate']); p.add_argument('run',type=Path); a=p.parse_args(); job=read(a.run/'job.json')
    fast_cuda = bool(job.get('fast_cuda', False))
    if fast_cuda and (job['device'] != 'cuda' or job['method'] not in ('hpl', 'rcus')):
        raise ValueError('Invalid fast CUDA configuration')
    os.environ['TANO_FAST_CUDA'] = '1' if fast_cuda else '0'
    if a.phase=='evaluate': evaluate(a.run)
    elif a.phase=='train':
        from train import train
        train(job,a.run)
    else: infer(job,a.run)


if __name__=='__main__': main()
