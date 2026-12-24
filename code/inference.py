"""Frozen-model annotation. No evaluation labels are read here."""
from pathlib import Path
import numpy as np
import torch
from core import Local, TanoRuntime


def annotate(process, seed, checkpoint, knowledge=None, split='test', threads=4, records=None):
    rt = TanoRuntime(process, seed, threads)
    if records is None:
        names = ('ul_test_seen', 'ul_test_unseen') if split == 'test' else ('ul_train_seen',) if split == 'train' else (split,)
        records = [r for name in names for r in rt.ds.visible_records(name)]
    checkpoint = Path(checkpoint)
    if knowledge is None:
        knowledge = checkpoint.parent / '500_models.pt'
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if ck.get('step') != 600:
        raise ValueError('Expected the final 600-step checkpoint')
    weights = torch.load(knowledge, map_location='cpu', weights_only=True)
    model = Local(rt.hyrsm, seed, rt.teacher)
    model.load_state_dict(weights['local'], strict=True)
    L = rt.lencode(model, records)
    dynamic = rt.dyn.DynamicModel()
    dynamic.load_state_dict(weights['dynamic'], strict=True)
    D = rt.dencode(dynamic, records, rt.dcache(records))
    rr, _ = rt.decision_records(L, D, cal=ck['cal'], records=records,
                                anchors=rt.anchors if split in ('train','ul_train_seen') else {})
    context, f = rt.rl.state(rr[0], 0, [])
    agent = rt.rl.UniAgent(len(context), f.shape[-1], ck['temperature'])
    agent.a.load_state_dict(ck['actor'], strict=True)
    agent.q.load_state_dict(ck['critic'], strict=True)
    agent.a.eval(); agent.q.eval()
    with torch.no_grad():
        actions, probabilities, _, _ = rt.rl.rollout(rr, agent)
    out = {}
    for i,r in enumerate(rr):
        out[r['id']] = dict(actions=actions[i], probabilities=probabilities[i], local=r['pure_score'], fusion=r['sc'])
        if 'dynamic_score' in r:
            out[r['id']]['dynamic'] = r['dynamic_score']
    return records, out


def save_annotations(path, outputs):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = {'actions', 'probabilities'}
    np.savez_compressed(path, **{f'{rid}/{key}': value for rid,row in outputs.items()
                                for key,value in row.items() if key in fields})


def labels(outputs):
    return {rid: np.floor(row['actions'] + .5).astype(int) for rid,row in outputs.items()}
