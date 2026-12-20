"""Post-training candidate and trajectory analysis for E1."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]



def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)


def baseline(run):
    """Read final predictions; reconstruct candidate support from the fitted model."""
    if (run/'final.json').is_file():
        run = run/read(run/'final.json')['directory']
    job = read(run/'job.json')
    method = job['method']
    name = 'timesiam' if method == 'timesiam_fine' else method
    with (run/'predictions.csv').open(newline='', encoding='utf-8') as f:
        labels = {(x['record_id'], int(x['window_idx'])): int(x['tau_steps'])
                  for x in csv.DictReader(f) if x['split'] == 'test'}
    import torch
    from common import load, setup
    from data import load_inference, ds
    from candidate import CandidateTCN, CandidateRegression
    from siamese import model as siam_model
    os.environ['TANO_FAST_CUDA'] = '1' if job.get('fast_cuda') else '0'
    device = setup(job['seed'], job['device'], job['threads'])
    ck = load(run/'checkpoint.pt')
    if name == 'timesiam':
        net = siam_model()
    elif name in ('tcn', 'mt'):
        net = CandidateTCN(16, .1)
    else:
        net = CandidateRegression(**ck['extra'], dropout=.05 if name=='hpl' else .1, ranking=name=='rcus')
    net = net.to(device)
    net.load_state_dict(ck['models'].get('teacher', ck['models']['net']))
    net.eval()
    x, keys = load_inference('test', ck['norm'])
    support, hidden = [], []
    captured = []
    hook = net.head.register_forward_hook(lambda _m, inputs, output: captured.append((inputs[0].detach(), output.detach())))
    with torch.no_grad():
        for batch in torch.as_tensor(x, device=device).split(job.get('infer_batch', 4)):
            captured.clear()
            net(batch)
            if len(captured) != 1:
                raise ValueError('Expected one candidate-head call')
            h, logits = captured[0]
            hidden.extend(h.reshape(len(batch), ds.MAX_LAG+1, -1).cpu().numpy())
            support.extend(logits.reshape(len(batch), ds.MAX_LAG+1).softmax(-1).cpu().numpy())
    hook.remove()
    return name, job['seed'], labels, {k[:2]: v for k,v in zip(keys,support)}, {k[:2]: v for k,v in zip(keys,hidden)}


def read_tano(path,seed):
    labels,support={},{}
    with np.load(path,allow_pickle=False) as v:
        for key in v.files:
            if not key.endswith('/actions'): continue
            rid=key.rsplit('/',1)[0]
            for k,(a,p) in enumerate(zip(v[key],v[f'{rid}/probabilities'])):
                labels[rid,k]=int(np.floor(a+.5)); support[rid,k]=p
    return 'TANO',seed,labels,support,{}


def partial_spearman(x, y, z):
    z = np.column_stack([np.ones(len(z)), rankdata(z)])
    x, y = rankdata(x), rankdata(y)
    x = x-z@np.linalg.lstsq(z,x,rcond=None)[0]
    y = y-z@np.linalg.lstsq(z,y,rcond=None)[0]
    return float(np.corrcoef(x,y)[0,1])


def analyze(item, truth):
    method, seed, labels, support, hidden = item
    if set(labels) != set(truth):
        raise ValueError('Prediction coverage differs from the test split')
    paths, ranks, aligned, joint = [], [], [], []
    rsa_h, rsa_p, rsa_partial, all_rank = [], [], [], []
    all_error, all_change, actual_change, predicted_change = [], [], [], []
    for rid in sorted({k[0] for k in truth}):
        keys = sorted((k for k in truth if k[0]==rid), key=lambda k:k[1])
        y = np.array([truth[k] for k in keys]); pred = np.array([labels[k] for k in keys])
        all_error.extend(pred-y); all_change.extend(np.abs(np.diff(pred-y)))
        actual_change.extend(np.diff(y)); predicted_change.extend(np.diff(pred))
        for k,t,p in zip(keys,y,pred):
            paths.append(dict(method=method,seed=seed,record_id=rid,window_idx=k[1],truth=t,label=p))
        dy = pdist(y[:,None], 'cityblock')
        if hidden:
            h = np.stack([hidden[k] for k in keys]).reshape(len(keys),-1)
            rsa_h.append(spearmanr(pdist(h, 'cosine'), dy).statistic)
        if support:
            p = np.stack([support[k] for k in keys]); p = p/p.sum(1,keepdims=True)
            d = pdist(np.cumsum(p,axis=1)[:,:-1], 'cityblock')
            rsa_p.append(spearmanr(d,dy).statistic)
            rsa_partial.append(partial_spearman(d,dy,pdist(np.arange(len(y))[:,None],'cityblock')))
            true = p[np.arange(len(y)),y]
            rank = 1+(p>true[:,None]).sum(1)+.5*((p==true[:,None]).sum(1)-1)
            all_rank.extend(rank)
            for k,t,row in zip(keys,y,p):
                aligned.extend(dict(method=method,seed=seed,record_id=rid,window_idx=k[1],offset=j-int(t),support=float(v)) for j,v in enumerate(row))
    e = np.asarray(all_error); a,b = np.array(actual_change),np.array(predicted_change)
    for (i,j), n in zip(*np.unique(np.column_stack([a,b]),axis=0,return_counts=True)):
        joint.append(dict(method=method,seed=seed,true_change=int(i),predicted_change=int(j),probability=n/len(a)))
    row = dict(method=method,seed=seed,acc=100*(e==0).mean(),mae=np.abs(e).mean(),rmse=np.sqrt((e**2).mean()),delta_mae=np.mean(all_change),
               false_switch=100*(b[a==0]!=0).mean(),missed_change=100*(b[a!=0]==0).mean(),direction_acc=100*(np.sign(b[a!=0])==np.sign(a[a!=0])).mean(),
               hidden_rsa=np.nanmean(rsa_h) if rsa_h else '',support_rsa=np.nanmean(rsa_p) if rsa_p else '',partial_support_rsa=np.nanmean(rsa_partial) if rsa_partial else '',
               mean_rank=np.mean(all_rank) if all_rank else '')
    if all_rank:
        for k in range(1,11):
            ranks.append(dict(method=method,seed=seed,k=k,coverage=100*(np.asarray(all_rank)<=k).mean()))
    return row, paths, ranks, aligned, joint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--process', choices=('tep','bd'),required=True)
    p.add_argument('--e1',type=Path,default=ROOT/'results/E1')
    p.add_argument('--seeds',nargs='+',type=int,default=[1,11,101,1001,2026])
    p.add_argument('--baseline-runs', nargs='*', type=Path, default=[], help='Final baseline folders or folders containing final.json')
    p.add_argument('--output', type=Path, default=ROOT/'results'/'E1'/'analysis')
    a = p.parse_args()
    os.environ['TEP_DATA']=str(ROOT/'data/tep/ARX')
    os.environ['TANO_BD_DATA']=str(ROOT/'data/bd/processed')
    sys.path[:0]=[str(HERE/('bd_baselines' if a.process=='bd' else 'baselines')),str(HERE/'baselines'),str(ROOT/'code'/a.process)]
    from data import ds
    truth = {(r.rid,k):int(y) for r in ds.visible_records('ul_test_seen')+ds.visible_records('ul_test_unseen') for k,y in enumerate(ds.load_window_truth(r.rid,'UL_test'))}
    items = [read_tano(a.e1/a.process/f'seed{s}'/'test.npz',s) for s in a.seeds]+[baseline(r) for r in a.baseline_runs]
    if len({(i[0],i[1]) for i in items}) != len(items): p.error('Select one run per method and seed')
    summary, paths, ranks, aligned, joint = [], [], [], [], []
    for item in items:
        row, pp, rr, aa, jj = analyze(item, truth)
        summary.append(row); paths.extend(pp); ranks.extend(rr); aligned.extend(aa); joint.extend(jj)
    a.output=a.output/a.process
    a.output.mkdir(parents=True, exist_ok=True)
    for name, rows in [('by_seed.csv',summary),('paths.csv',paths),('topk.csv',ranks),('aligned_support.csv',aligned),('joint_changes.csv',joint)]:
        write(a.output/name,rows)
    agg=[]
    for method in sorted({r['method'] for r in summary}):
        part=[r for r in summary if r['method']==method]; row=dict(method=method,seeds=len(part))
        for k in summary[0]:
            if k in ('method','seed'): continue
            v=[r[k] for r in part if r[k]!='']
            row[k+'_mean']=np.mean(v) if v else ''; row[k+'_std']=np.std(v,ddof=1) if len(v)>1 else ''
        agg.append(row)
    write(a.output/'aggregate.csv',agg)
    print(a.output)


if __name__ == '__main__':
    main()
