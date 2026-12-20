"""Nested reference budgets, with calibration labels counted in the budget."""
import argparse
import numpy as np
from pathlib import Path
from settings import ROOT, SEEDS
from core import load_process_modules
from experiments.splits import make_split, locations, run_split, evaluate_archive


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--process',choices=('tep','bd'),required=True)
    p.add_argument('--budget',type=int,choices=(5,10,15,20),required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--out',type=Path,default=ROOT/'results/E4')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--models',type=Path,help='Reuse the archived 20-label model')
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args(); ds=load_process_modules(a.process,a.threads).ds
    source=Path(ds.DATA); keys=('dl_train','ul_train_seen','ul_test_seen','ul_test_unseen')
    records={k:[r.rid for r in ds.visible_records(k)] for k in keys}
    # One nested reference subset for all training seeds; preserve canonical order.
    chosen=set(np.random.default_rng(1).permutation(len(records['dl_train']))[:a.budget])
    records['dl_train']=[rid for i,rid in enumerate(records['dl_train']) if i in chosen]
    root=a.out/a.process/f'n{a.budget}'; data=root/'data'
    if not (a.budget==20):
        make_split(source,data,records,locations(source))
    if a.prepare_only: print('Reuse E1' if a.budget==20 else data); return
    for seed in a.seeds:
        run=root/f'seed{seed}'
        if a.budget==20: evaluate_archive(a.process,seed,a.models,run/'evaluation',a.threads)
        else: run_split(a.process,seed,data,run,a.threads)

if __name__=='__main__': main()
