"""Read Batch Distillation observations and separate evaluation labels."""
import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get('TANO_BD_DATA', ROOT/'data/bd/processed'))
MAX_LAG = 90
WINDOW = 240
STEP_MINUTES = 1/60
N_CANDIDATES = MAX_LAG + 1
TOKENS = 24
CANDIDATES = np.arange(N_CANDIDATES)


def compute_device():
    import torch
    return torch.device(os.environ.get('TANO_DEVICE', 'cpu'))


@dataclass(frozen=True)
class Record:
    rid: str
    x: np.ndarray
    y: np.ndarray
    source: str
    mode: int | None = None

    @property
    def count(self):
        return (len(self.x)-MAX_LAG)//WINDOW


def load_observation(path, source='external'):
    path = Path(path)
    with np.load(path, allow_pickle=False) as a:
        x, y = (np.asarray(a[k], dtype='f') for k in ('x','y'))
    if x.ndim != 1 or x.shape != y.shape or len(x) < MAX_LAG+WINDOW:
        raise ValueError(f'Invalid observation: {path}')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f'Non-finite observation: {path}')
    return Record(path.stem, x, y, source)


def _files(split):
    if (DATA / "split.json").exists():
        order = json.loads((DATA / "split.json").read_text())["records"]
        folder = {"dl_train":"DL", "ul_train_seen":"UL_train", "ul_test_seen":"UL_test", "ul_test_unseen":"UL_test"}[split]
        return [DATA / "semi-synthetic" / folder / (rid + ".npz") for rid in order.get(split, [])]
    if split == 'ul_test_unseen':
        return []
    folder = {'dl_train':'DL', 'ul_train_seen':'UL_train', 'ul_test_seen':'UL_test'}[split]
    root = DATA/'semi-synthetic'/folder
    if split == 'dl_train':
        order = json.loads((DATA/'manifest.json').read_text())['reference_order']
        return [root/f'{rid}.npz' for rid in order]
    return sorted(root.glob('*.npz'))


def visible_records(split):
    return [load_observation(p, split) for p in _files(split)]


def reference_labels():
    out = []
    for p in _files('dl_train'):
        with np.load(DATA/'labels/DL'/p.name, allow_pickle=False) as a:
            delay = int(a['window_tau_steps'][0])
        if not 0 <= delay <= MAX_LAG:
            raise ValueError(f'Reference outside candidate range: {p}')
        out.append(dict(id=p.stem, tau_steps=delay))
    return out


def load_window_truth(record_id, split):
    with np.load(DATA/'evaluation/window_labels'/split/f'{record_id}.npz', allow_pickle=False) as a:
        return a['window_tau_steps'].astype(int)


def window(record, index):
    if not 0 <= index < record.count:
        raise IndexError(index)
    s = index*WINDOW
    return record.x[s:s+MAX_LAG+WINDOW].copy(), record.y[s+MAX_LAG:s+MAX_LAG+WINDOW].copy()


def check(require_truth=False):
    for split, records, windows in [('dl_train',20,20),('ul_train_seen',75,1716),('ul_test_seen',23,454)]:
        rs = visible_records(split)
        assert len(rs) == records and sum(r.count for r in rs) == windows
        assert all((len(r.x)-MAX_LAG) % WINDOW == 0 for r in rs)
        if split == 'dl_train':
            assert len(reference_labels()) == 20
        elif require_truth:
            role = 'UL_train' if split == 'ul_train_seen' else 'UL_test'
            for r in rs:
                y = load_window_truth(r.rid, role)
                assert y.shape == (r.count,) and np.all((y>=0)&(y<=MAX_LAG))
        print(split, records, windows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--require-truth', action='store_true')
    check(p.parse_args().require_truth)
