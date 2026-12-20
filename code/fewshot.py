"""Few-shot baseline inference."""
from __future__ import annotations

import json

import numpy as np
import torch

from settings import fewshot_dir
from core import load_process_modules


def fewshot_scores(process: str, seed: int, split: str = 'ul_train_seen',
                   threads: int = 4, use_cache: bool = True):
    """Return records and per-window candidate scores for the primary few-shot member."""
    m = load_process_modules(process, threads)
    ds, hyrsm = m.ds, m.hyrsm
    fs = fewshot_dir(process, seed)
    cfg = json.loads((fs / 'config.json').read_text(encoding='utf8'))
    if cfg['primary_seed'] != seed:
        raise ValueError(f'{fs}: primary_seed {cfg["primary_seed"]} != requested {seed}')
    names = ('ul_test_seen','ul_test_unseen') if split == 'test' else ('ul_train_seen',) if split == 'train' else (split,)
    records = [r for name in names for r in ds.visible_records(name)]
    if not records:
        raise ValueError(f'No records available for split {split} in process {process}')

    if use_cache and split in ('train','ul_train_seen'):
        cache = fs / f'train_scores_{seed}.npz'
        if cache.exists():
            with np.load(cache, allow_pickle=False) as v:
                if (set(v.files) == {r.rid for r in records}
                        and all(v[r.rid].shape == (r.count, ds.MAX_LAG + 1)
                                for r in records)):
                    return records, {r.rid: np.array(v[r.rid]) for r in records}

    ck = torch.load(fs / 'checkpoints' / f'hyrsm_seed{seed}.pt',
                    map_location='cpu', weights_only=True)
    if process == 'bd':
        ds.TOKENS = int(ck['model_state_dict']['encoder.position'].shape[1])
        hyrsm.TOKENS = ds.TOKENS
    torch.manual_seed(seed)
    model = hyrsm.build_model(seed).to('cpu')
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.eval()
    scaler = ck['scaler']
    dl = {r.rid: r for r in ds.visible_records('dl_train')}
    support = []
    for q in ck['refs']:
        x, y = ds.window(dl[q['id']], 0)
        support.append(hyrsm.candidate_pairs(x, y, [int(q['tau_steps'])], scaler)[0])
    bank = model.encoder(torch.stack(support).to('cpu'))
    n_candidates = ds.MAX_LAG + 1
    scores = {}
    with torch.no_grad():
        for rec in records:
            outs = []
            for start in range(0, rec.count, 2):
                stop = min(start + 2, rec.count)
                pairs = torch.cat([
                    hyrsm.candidate_pairs(*ds.window(rec, i),
                                          range(n_candidates), scaler)
                    for i in range(start, stop)
                ], dim=0).to('cpu')
                relation = model.encoder(pairs)
                s = model.score_encoded(relation, bank)
                outs.append(s.cpu().numpy().reshape(stop - start, n_candidates))
            scores[rec.rid] = np.concatenate(outs, axis=0)
    return records, scores
