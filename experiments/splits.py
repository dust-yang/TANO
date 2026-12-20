"""Isolated experiment splits and subprocess training/evaluation."""
import json
import shutil
import subprocess
import sys
from settings import ROOT


def copy_record(source, target, rid, old, new):
    for folder in ('semi-synthetic','labels','evaluation/window_labels','evaluation/pointwise_truth'):
        p=source/folder/old/f'{rid}.npz'
        if not p.exists(): continue
        # UL truth is never copied into a training-visible labels directory.
        if folder=='labels' and new!='DL': continue
        q=target/folder/new/p.name; q.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(p,q)


def make_split(source,target,records,locations):
    if target.exists():
        existing=json.loads((target/"split.json").read_text())["records"]
        if existing!=records: raise ValueError(f"Existing split differs: {target}")
        return
    target.mkdir(parents=True,exist_ok=False)
    roles={'dl_train':'DL','ul_train_seen':'UL_train','ul_test_seen':'UL_test','ul_test_unseen':'UL_test','ul_unused':'UL_unused'}
    for key,ids in records.items():
        for rid in ids: copy_record(source,target,rid,locations[rid],roles[key])
    (target/'split.json').write_text(json.dumps({'records':records},indent=2),encoding='utf8')
    if (source/'manifest.json').exists():
        m=json.loads((source/'manifest.json').read_text()); m['reference_order']=records['dl_train']; (target/'manifest.json').write_text(json.dumps(m,indent=2),encoding='utf8')
    if (source/'dataset_manifest.json').exists(): shutil.copyfile(source/'dataset_manifest.json',target/'dataset_manifest.json')


def locations(source):
    return {p.stem:role for role in ('DL','UL_train','UL_test','UL_unused') for p in (source/'semi-synthetic'/role).glob('*.npz')}


def run_split(process,seed,data,run,threads):
    common=['--process',process,'--seed',str(seed),'--threads',str(threads),'--data-root',str(data.resolve())]
    run=run.resolve(); fs=run/'fewshot'; model=run/'model'
    def call(command,args): subprocess.run([sys.executable,str(ROOT/'code'/'main.py'),command,*common,*map(str,args)],cwd=ROOT,check=True)
    if not (fs/'config.json').exists(): call('fewshot',['--out',run])
    if not (model/'complete.json').exists(): call('train',['--out',model,'--fewshot-dir',fs])
    call('evaluate',['--checkpoint',model/'600_pre.pt','--fewshot-dir',fs,'--out',run/'evaluation'])


def evaluate_archive(process, seed, models, output, threads):
    args = ['--models', str(models.resolve())] if models is not None else []
    subprocess.run([sys.executable,str(ROOT/'code'/'main.py'),'evaluate','--process',process,'--seed',str(seed),'--threads',str(threads),*args,'--out',str(output.resolve())],cwd=ROOT,check=True)
