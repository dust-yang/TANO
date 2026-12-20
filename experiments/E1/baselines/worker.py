import argparse
import hashlib
import os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from common import read, dump, csvwrite, load, setup, metrics
from data import ds, guard, load_inference
from candidate import CandidateTCN, CandidateRegression
from siamese import model as siam_model
from train import train, predict


def predictions(keys, values, split):
    if not np.isfinite(values).all() or len(keys)!=len(values): raise ValueError('Invalid predictions')
    return [dict(split=split,record_id=rid,window_idx=k,mode=m,raw_tau=float(p),
                 tau_steps=int(np.clip(np.floor(p+.5),0,ds.MAX_LAG))) for (rid,k,m),p in zip(keys,values)]


def infer(job,run):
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
    groups.update({'test/seen':[r for r in groups['test/all'] if r['mode']<6],'test/unseen':[r for r in groups['test/all'] if r['mode']==6]})
    assert [len(g) for g in groups.values()]==[1065,426,355,71]
    csvwrite(run/'evaluated_predictions.csv',rows); out={k:metrics(v) for k,v in groups.items()}; dump(run/'metrics.json',out)
    print(out,flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('phase',choices=['train','infer','evaluate']); p.add_argument('run',type=Path); a=p.parse_args(); job=read(a.run/'job.json')
    if a.phase=='evaluate': evaluate(a.run)
    elif a.phase=='train': train(job,a.run)
    else: infer(job,a.run)


if __name__=='__main__': main()
