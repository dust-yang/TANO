"""TEP leave-one-mode-out; BD held-out operating-point analysis."""
import argparse
from pathlib import Path
from settings import ROOT, SEEDS
from core import load_process_modules
from experiments.splits import make_split, locations, run_split, evaluate_archive


def tep_fold(ds, mode):
    loc=locations(ds.DATA)
    by_key={tuple(rid.split('_')[:3]):rid for rid in loc}
    def swap(rid):
        m,kind,run=rid.split('_')[:3]
        m='Mode6' if m==f'Mode{mode}' else f'Mode{mode}' if m=='Mode6' else m
        return by_key[m,kind,run]
    keys=('dl_train','ul_train_seen','ul_test_seen','ul_test_unseen')
    return {k:[swap(r.rid) for r in ds.visible_records(k)] for k in keys}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--process',choices=('tep','bd'),required=True)
    p.add_argument('--mode',type=int,choices=range(1,7))
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--out',type=Path,default=ROOT/'results/E5')
    p.add_argument('--e1',type=Path,default=ROOT/'results/E1')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--models',type=Path)
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args()
    if a.process=='bd':
        if a.mode is not None or a.prepare_only:
            p.error('BD reuses the six unseen conditions from E1.')
        from .summary import summarize_unseen
        summarize_unseen('bd', a.e1, a.out, a.seeds, a.threads)
        return
    if a.mode is None: p.error('--mode required for TEP')
    ds=load_process_modules('tep',a.threads).ds
    source=Path(ds.DATA)
    root=a.out/'tep'/f'mode{a.mode}'; data=root/'data'
    if not (a.mode==6):
        make_split(source,data,tep_fold(ds,a.mode),locations(source))
    if a.prepare_only: print('Reuse E1' if a.mode==6 else data); return
    for seed in a.seeds:
        run=root/f'seed{seed}'
        if a.mode==6: evaluate_archive('tep',seed,a.models,run/'evaluation',a.threads)
        else: run_split('tep',seed,data,run,a.threads)

if __name__=='__main__': main()
