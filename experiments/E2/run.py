"""Train and evaluate TANO ablations."""
import argparse
from pathlib import Path
from settings import ROOT, SEEDS, model_paths
from evaluate import metrics, truth, write_rows, summary
from inference import annotate, labels


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('train','evaluate'))
    p.add_argument('--process',choices=('tep','bd'),required=True)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--variant',choices=('A1','A2','A3'),default='A1')
    p.add_argument('--models',type=Path)
    p.add_argument('--trained',type=Path,help='Optional root of newly trained A1/A2/A3 runs')
    p.add_argument('--out',type=Path,default=ROOT/'results/E2')
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if a.command=='train':
        from training import train_tano
        train_tano(a.process,a.seed,a.threads,a.out/a.process/f'seed{a.seed}'/a.variant,variant=a.variant)
        return
    rows=[]
    for seed in a.seeds:
        for v in ('A1','A2','A3','TANO'):
            ck, knowledge = model_paths(a.process, seed, a.models, v)
            if a.trained and v != 'TANO':
                folder = a.trained/a.process/f'seed{seed}'/v
                ck, knowledge = folder/'600_pre.pt', folder/'500_models.pt'
            records,out=annotate(a.process,seed,ck,knowledge,variant=v,threads=a.threads)
            y=truth(a.process,records)
            rows.append(dict(process=a.process,seed=seed,method=v,**metrics(labels(out),y)))
            print(rows[-1],flush=True)
    write_rows(a.out/a.process/'runs.csv',rows); write_rows(a.out/a.process/'summary.csv',summary(rows))
    effects=[]
    for seed in a.seeds:
        s={r['method']:r['acc'] for r in rows if r['seed']==seed}
        effects.append(dict(seed=seed,actor_local=s['A3']-s['A1'],actor_dynamic=s['TANO']-s['A2'],dynamic_ordinary=s['A2']-s['A1'],dynamic_shared=s['TANO']-s['A3'],interaction=s['TANO']-s['A2']-s['A3']+s['A1']))
    write_rows(a.out/a.process/'effects.csv',effects)

if __name__=='__main__': main()
