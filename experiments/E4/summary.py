import argparse,csv
from pathlib import Path
from settings import ROOT
from evaluate import summary,write_rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--runs',type=Path,default=ROOT/'results/E4'); a=p.parse_args()
    rows=[]
    for path in sorted(a.runs.glob('*/n*/seed*/evaluation/metrics.csv')):
        process,budget,seed=path.relative_to(a.runs).parts[:3]
        with path.open() as f:
            for r in csv.DictReader(f):
                rows.append(dict(process=process,budget=int(budget[1:]),seed=int(seed[4:]),method=r['method'],**{k:float(v) for k,v in r.items() if k!='method'}))
    write_rows(a.runs/'runs.csv',rows); write_rows(a.runs/'summary.csv',summary(rows,('process','budget','method')))
