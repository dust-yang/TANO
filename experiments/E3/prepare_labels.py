"""Export TEP labels for downstream experiments from the trained TANO model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from settings import ROOT, model_paths
from inference import annotate, labels
from core import load_process_modules


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=[1])
    p.add_argument('--output',type=Path,default=ROOT/'outputs/annotation_labels')
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    mp=a.output/'manifest.json'; manifest=json.loads(mp.read_text()) if mp.exists() else {}
    ds=load_process_modules('tep',a.threads).ds
    for seed in a.seeds:
        ck, knowledge = model_paths('tep', seed, a.models)
        rows=[]
        # Reuse saved training labels.
        with np.load(ck.with_suffix('.npz')) as ar:
            for r in ds.visible_records('ul_train_seen'):
                v=np.floor(ar[f'{r.rid}/actions']+.5).astype(int)
                assert len(v)==r.count
                rows.extend(('train',r.rid,k,int(x)) for k,x in enumerate(v))
        _,out=annotate('tep',seed,ck,knowledge,threads=a.threads)
        for rid,v in labels(out).items(): rows.extend(('test',rid,k,int(x)) for k,x in enumerate(v))
        assert len(rows)==1491
        path=a.output/str(seed)/'TANO.csv'; path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f); w.writerow(('split','record_id','window_idx','tau_steps')); w.writerows(sorted(rows))
        manifest[str(seed)]={'TANO':{'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}}
        mp.write_text(json.dumps(manifest,indent=2),encoding='utf8')
        print(path)

if __name__=='__main__': main()
