"""Merge E1 main-model and completed external-baseline metrics."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from settings import ROOT
from evaluate import write_rows, summary

NAMES={'tcn':'Supervised TCN','mt':'Mean Teacher','hpl':'HPL','rcus':'SSR-RCUS','timesiam':'TimeSiam','timesiam_fine':'TimeSiam'}


def collect(roots,process):
    rows=[]; seen=set()
    for root in roots:
        pointers=[root/'final.json'] if (root/'final.json').exists() else sorted(root.rglob('final.json'))
        for pointer in pointers:
            run=(pointer.parent/json.loads(pointer.read_text())['directory']).resolve()
            if run in seen: continue
            seen.add(run)
            job=json.loads((run/'job.json').read_text()); v=json.loads((run/'metrics.json').read_text())['test/all']
            if job.get('smoke') or job['method'] not in NAMES: continue
            expected=426 if process=='tep' else 454
            if v['n']!=expected: raise ValueError(f'Wrong test coverage: {run}')
            with (run/'evaluated_predictions.csv').open(newline='') as f:
                e=np.array([int(r['tau_steps'])-int(r['truth']) for r in csv.DictReader(f) if r['split']=='test'])
            if len(e)!=expected: raise ValueError(run)
            rows.append(dict(process=process,seed=job['seed'],method=NAMES.get(job['method'],job['method']),n=v['n'],acc=100*v['accuracy'],mae=v['mae'],rmse=v['rmse'],within1=100*v['within1'],within2=100*float((np.abs(e)<=2).mean()),delta_mae=v['delta_mae']))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--process',choices=('tep','bd'),required=True); p.add_argument('--e1',type=Path,default=ROOT/'results/E1'); p.add_argument('--baselines',type=Path,nargs='*',default=[]); a=p.parse_args()
    with (a.e1/a.process/'test/runs.csv').open(newline='') as f:
        rows=[dict(process=r['process'],method=r['method'],seed=int(r['seed']),**{k:float(v) for k,v in r.items() if k not in ('process','method','seed')}) for r in csv.DictReader(f) if r['method']=='TANO']
    rows+=collect(a.baselines,a.process)
    per_seed=[]
    for method,seed in sorted({(r['method'],r['seed']) for r in rows}):
        sub=[r for r in rows if r['method']==method and r['seed']==seed]
        per_seed.append(dict(process=a.process,method=method,seed=seed,repeats=len(sub),**{k:np.mean([r[k] for r in sub]) for k in ('n','acc','mae','rmse','within1','within2','delta_mae')}))
    out=a.e1/a.process/'test'; write_rows(out/'main_runs.csv',rows); write_rows(out/'main_by_seed.csv',per_seed); write_rows(out/'main_summary.csv',summary(per_seed))

if __name__=='__main__':main()
