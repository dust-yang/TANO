"""Evaluate Few-shot and TANO; optionally analyze candidate evidence."""
import argparse
from pathlib import Path
import numpy as np
from settings import ROOT, SEEDS, model_paths
from inference import annotate, labels, save_annotations
from fewshot import fewshot_scores
from evaluate import truth, metrics, write_rows, summary


def mechanism(outputs, target, seed, process):
    rows=[]
    pred=labels(outputs)
    for name in ('local','dynamic','fusion'):
        base={rid:row[name].argmax(1) for rid,row in outputs.items()}
        correct=sum(np.sum((base[r]!=target[r]) & (pred[r]==target[r])) for r in target)
        damage=sum(np.sum((base[r]==target[r]) & (pred[r]!=target[r])) for r in target)
        rows.append(dict(process=process,seed=seed,source=name,**metrics(base,target),corrected=int(correct),damaged=int(damage),net=int(correct-damage)))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--process',choices=('tep','bd'),required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--models',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'results/E1')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--split',choices=('train','test'),default='test')
    a=p.parse_args(); rows=[]; diag=[]
    for seed in a.seeds:
        ck, knowledge = model_paths(a.process, seed, a.models)
        records,out=annotate(a.process,seed,ck,knowledge,a.split,threads=a.threads)
        y=truth(a.process,records,a.split)
        _,fs=fewshot_scores(a.process,seed,a.split,a.threads)
        rows.extend([dict(process=a.process,seed=seed,method=name,**metrics(pred,y)) for name,pred in [('Few-shot',{r:fs[r].argmax(1) for r in fs}),('TANO',labels(out))]])
        diag.extend(mechanism(out,y,seed,a.process))
        save_annotations(a.out/a.process/f'seed{seed}'/f'{a.split}.npz',out,evidence=True)
        np.savez_compressed(a.out/a.process/f'seed{seed}'/f'{a.split}_fewshot.npz', **{r:fs[r].argmax(1) for r in fs})
        print(rows[-2:],flush=True)
    prefix=a.out/a.process/a.split
    write_rows(prefix/'runs.csv',rows); write_rows(prefix/'summary.csv',summary(rows)); write_rows(prefix/'mechanism.csv',diag)

if __name__=='__main__': main()
